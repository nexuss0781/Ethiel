// Inspect the serialized labels and audit an isolated first-answer update in memory.
#include "training.hpp"
#include <iomanip>
#include <iostream>
using namespace eth;

namespace {
double nll(const float* logits,U vocab,U target) {
    const double max=*std::max_element(logits,logits+vocab);
    double sum=0;
    for(U i=0;i<vocab;++i) sum+=std::exp(logits[i]-max);
    return std::log(sum)+max-logits[target];
}
size_t max_grad(const Param& p) {
    return std::max_element(p.g.begin(),p.g.end(),[](float a,float b){return std::abs(a)<std::abs(b);})-p.g.begin();
}
struct Probe { const char* name; Param* param; size_t index; float before,gradient; };
void audit_update(Model& model,const Sample& first,const Plan& plan) {
    model.zero_grad();
    const double before=model.loss(first,true);
    // The forward loss excludes the router auxiliary loss. Neither of these
    // tensors can affect any router logits, so CE-only differences apply even for MoE.
    auto& experts=model.blocks.back().experts;
    auto* down=&experts.front().down;
    for(auto& e:experts)
        if(std::abs(e.down.g[max_grad(e.down)])>std::abs(down->g[max_grad(*down)])) down=&e.down;
    std::vector<Probe> probes;
    for(auto [name,p]:{std::pair{"final_norm",&model.norm},{"last_expert_down",down}}) {
        const auto i=max_grad(*p);
        const float w=p->w[i], g=p->g[i], eps=.001f;
        const float hi=w+eps,lo=w-eps;
        p->w[i]=hi; const double up=model.loss(first,false);
        p->w[i]=lo; const double low=model.loss(first,false);
        p->w[i]=w;
        const double numeric=(up-low)/(double(hi)-lo);
        check(std::abs(g)>1e-5 && std::abs(g-numeric)<.002+.03*std::abs(g),"first-position gradient finite difference mismatch");
        probes.push_back({name,p,i,w,g});
        std::cout<<"gradient\t"<<name<<'\t'<<i<<'\t'<<g<<'\t'<<numeric<<'\n';
    }
    const double norm=update(model,plan,1);
    for(const auto& [name,p,i,w,g]:probes) {
        const double clipped=g*std::min(1.,double(plan.clip)/norm), lr=plan.rate(1);
        const double beta1=plan.beta1,beta2=plan.beta2;
        const float m=(1-beta1)*clipped, v=(1-beta2)*clipped*clipped;
        const double decayOnly=w*(p->decay?1-lr*plan.decay:1.);
        const float expected=decayOnly-lr*clipped/(std::abs(clipped)+plan.eps);
        check(std::abs(p->m[i]-m)<=1e-10+1e-6*std::abs(m) && std::abs(p->v[i]-v)<=1e-12+1e-6*v &&
              std::abs(p->w[i]-expected)<3e-7 && std::abs(p->w[i]-decayOnly)>lr*.5,
              "first-position AdamW moment or gradient-driven weight delta mismatch");
        std::cout<<"weight\t"<<name<<'\t'<<w<<'\t'<<p->w[i]<<'\t'<<expected<<'\t'<<decayOnly<<'\n';
    }
    std::cout<<"update\t"<<before<<'\t'<<model.loss(first,false)<<'\t'<<norm<<'\n';
}
}
int main(int argc,char** argv) try {
    check(argc==4 || argc==5,"Usage: audit-sft TOKENIZER CHECKPOINT DATASET [FIRST_STEP_LR] < prompts.tsv");
    const auto tok=Tokenizer::load(argv[1]);
    auto loaded=load_checkpoint(argv[2],tok);
    check(!loaded.optimizer,"Expected weights only");
    auto& model=*loaded.model;
    Dataset data(argv[3],tok);
    check(data.phase==Phase::sft && data.size()==32,"Expected 32 serialized SFT records");
    std::cout<<std::setprecision(10);
    size_t row=0;
    Sample first;
    for(std::string line;std::getline(std::cin,line);++row) {
        auto tab=line.find('\t'); check(tab!=line.npos && row<data.size(),"Bad fixture TSV");
        const auto id=line.substr(0,tab);
        const auto turns=parse_turns(line.substr(tab+1));
        check(turns.size()==2 && turns[0].role==usr && turns[1].role==asst,"Bad fixture roles");
        const auto prompt=conversation(tok,{turns[0]},true).tokens;
        const auto answer=tok.encode(turns[1].text);
        auto sample=data.at(row);
        check(!answer.empty() && prompt.back()==asst && sample.tokens.size()==prompt.size()+answer.size()+1 &&
              std::equal(prompt.begin(),prompt.end(),sample.tokens.begin()) &&
              std::equal(answer.begin(),answer.end(),sample.tokens.begin()+prompt.size()) && sample.tokens.back()==eot,
              "Serialized prompt, answer tokens or EOT differ from reference");
        for(size_t i=0;i<sample.tokens.size();++i) check(sample.mask[i]==(i>=prompt.size()),"Bad serialized SFT mask");
        auto input=sample.tokens; input.pop_back();
        const auto logits=model.logits(input);
        double firstNll=0,tailNll=0,eotNll=0;
        for(size_t pos=prompt.size();pos<sample.tokens.size();++pos) {
            const auto loss=nll(logits.data()+(pos-1)*model.c.vocab,model.c.vocab,sample.tokens[pos]);
            if(pos==prompt.size()) firstNll=loss;
            else if(pos==sample.tokens.size()-1) eotNll=loss;
            else tailNll+=loss;
        }
        check(std::abs(model.loss(sample,false)-(firstNll+tailNll+eotNll))<.002,"Shifted-logit NLL disagrees with training loss");
        std::cout<<"row\t"<<id<<'\t'<<answer.front()<<'\t'<<answer.size()<<'\t'<<firstNll<<'\t'<<tailNll<<'\t'<<eotNll<<'\n';
        if(row==0) {
            first=sample; first.tokens.resize(prompt.size()+1); first.mask.resize(prompt.size()+1);
            check(first.targets()==1 && std::abs(model.loss(first,false)-firstNll)<.002,"Isolated first label differs from full sequence");
        }
    }
    check(row==data.size(),"Missing fixture rows");
    if(argc==5) {
        Plan plan; plan.steps=1; plan.warmup=0; plan.lr=plan.min_lr=real(argv[4]);
        plan.validate();
        audit_update(model,first,plan); // In-memory only. No checkpoint is written by this binary.
    }
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
