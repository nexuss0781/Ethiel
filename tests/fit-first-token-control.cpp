// Diagnostic dense trainer only. Do not use for MoE: two backward calls would
// couple the weighting intervention to the MoE auxiliary routing gradient.
#include "training.hpp"
#include <iostream>
using namespace eth;

int main(int argc,char** argv) try {
    check(argc==6,"Usage: fit-first-token-control TOKENIZER INIT DATASET OUTPUT_DIRECTORY FIRST_WEIGHT");
    const auto tok=Tokenizer::load(argv[1]);
    auto init=load_checkpoint(argv[2],tok);
    auto& model=*init.model;
    const auto& plan=init.state.plan;
    Dataset data(argv[3],tok);
    const U firstWeight=number(argv[5]);
    check(firstWeight==1 || firstWeight==4,"Expected a registered weight (1 or 4)");
    check(!init.optimizer && init.state.phase==Phase::pretrain && init.state.step==0 && !model.c.moe() &&
          plan.batch==1 && plan.steps==1024 && data.phase==Phase::sft && data.size()==32 && data.context<=model.c.context,
          "Expected a fresh bounded dense fitting control");
    const auto out=std::filesystem::path(argv[4]);
    check(std::filesystem::is_directory(out) && std::filesystem::is_empty(out),"Expected empty scratch output directory");
    std::vector<size_t> firstPositions;
    for(size_t i=0;i<data.size();++i) {
        auto sample=data.at(i);
        const size_t first=std::find(sample.mask.begin(),sample.mask.end(),1)-sample.mask.begin();
        check(first>0 && first+1<sample.mask.size() && sample.tokens[first-1]==asst && sample.tokens.back()==eot &&
              std::all_of(sample.mask.begin()+first,sample.mask.end(),[](uint8_t x){return x==1;}) &&
              std::find(sample.tokens.begin()+first,sample.tokens.end(),eot)==sample.tokens.end()-1,
              "Expected one contiguous assistant answer followed by EOT");
        firstPositions.push_back(first);
    }
    Order order(data.size(),plan.seed);
    for(U step=1;step<=plan.steps;++step) {
        const size_t index=order.at(step-1);
        auto sample=data.at(index);
        model.zero_grad();
        const float denominator=sample.targets()+firstWeight-1;
        model.loss(sample,true,1.f/denominator);
        if(firstWeight>1) {
            // Add (w-1) times the first-label gradient. The causal prefix, target
            // and position remain unchanged; only this target's weight changes.
            const auto first=firstPositions[index];
            sample.tokens.resize(first+1);
            sample.mask.resize(first+1);
            model.loss(sample,true,float(firstWeight-1)/denominator);
        }
        check(update(model,plan,step)>0,"Zero gradient in the fitting control");
        if(step%32==0) {
            save_checkpoint((out/(std::to_string(step)+".ethckpt")).string(),model,tok,{Phase::sft,plan,step,data.identity},false);
            std::cout<<"check="<<step<<" first_weight="<<firstWeight<<'\n';
        }
    }
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
