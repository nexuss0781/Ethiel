// Fixed small synthetic diagnostics. Validation names, values and wording are not
// taken from the training rows; the one-turn grounded validation is itself paired.
export const canary=Object.freeze([
  ['The locker code is', 'What is the locker code?', '1','2'],
  ['The room number is', 'What is the room number?', '2','3'],
  ['The ticket number is', 'What is the ticket number?', '3','4'],
  ['The box label is', 'What is the box label?', '4','1'],
  ['The flag is', 'What color is the flag?', 'red','blue'],
  ['The bag is', 'What color is the bag?', 'blue','green'],
  ['The cup is', 'What color is the cup?', 'green','gold'],
  ['The key is', 'What color is the key?', 'gold','red'],
].flatMap(([fact,question,a,b],i)=>[a,b].map((answer,j)=>({id:`c${i}-${j}`,group:'grounded',pair:i,
  user:`${fact} ${answer}. ${question} Reply with just the answer.`,answer}))));

const trainingFacts=[['Mira','drawer','plum','pear'],['Ivo','shelf','linen','wool'],['Ari','pocket','ring','coin'],
  ['Lea','cart','reed','fern'],['Jo','crate','milk','tea'],['Sol','basket','glass','stone'],
  ['Vik','desk','chalk','ink'],['Uma','jar','anise','cumin'],['Tao','rack','belt','boot'],
  ['Dia','table','salt','lime'],['Paz','locker','rope','nail'],['Kai','bin','cork','wire']];
const heldFacts=[['Enid','satchel','map','comb'],['Rafi','case','fig','date'],['Nell','tote','soap','wax'],['Oren','tray','pin','bead']];
const grounded=(items,held)=>items.flatMap(([name,place,a,b],i)=>[a,b].map((answer,j)=>({ id:`g${i}-${j}`,group:'grounded',pair:i,
  user:held?`Inventory note: ${name} put ${answer} in the ${place}. Name the item in the ${place}. Output the item only.`:
    `${name} keeps ${answer} in the ${place}. What does ${name} keep there? Reply with exactly the item name.`,answer})));
const trainingWords='lamp seed boat nest bell star shelf drum leaf clay sun moon mug mask skate nut vest whip pen key rain sand gate tile'.split(' ');
const heldWords='brush dawn cloud pebble dusk chair quill ribbon'.split(' ');
const instruction=(items,held)=>items.map((answer,i)=>({id:`i${i}`,group:'instruction',
  user:held?`Your entire reply must be this label, with no punctuation: ${answer}`:
    (i%2?`Type ${answer} and nothing more.`:`Repeat this word exactly: ${answer}`),answer}));
export const oneTrain=[...grounded(trainingFacts,false),...instruction(trainingWords,false)];
export const oneValidation=[...grounded(heldFacts,true),...instruction(heldWords,true)];

const trainValues=[['apple','lemon'],['cedar','birch'],['wren','dove'],['tuna','cod'],['oat','rye'],['iris','rose'],
  ['hill','vale'],['oak','pine'],['silk','felt'],['elm','ash'],['mint','dill'],['steel','zinc']];
const heldValues=[['amber','coral'],['aspen','larch'],['gull','tern'],['codex','scroll']];
const dialogs=(values,held)=>values.flatMap(([a,b],i)=>{
  const base=held?`Save this session label: ${a}. Say OK only.`:`Remember my label ${a}. Respond OK and wait.`;
  return [
    {id:`m${i}-remember`,group:'remember',user:base,first:'OK',follow:held?'Which label did I save? Label only.':'What label did I tell you to remember? Reply only with the label.',answer:a},
    {id:`m${i}-correct`,group:'correct',user:base,first:'OK',follow:held?`Replace the saved label with ${b}. Give me the updated label, nothing else.`:
      `Correction: the label is ${b}. What is my label now? Label only.`,answer:b},
    {id:`m${i}-clarify`,group:'clarify',user:held?`Two choices for my label are ${a} and ${b}. I have not picked. Say OK only.`:
      `The possible labels are ${a} and ${b}; I have not chosen a label. Say OK.`,first:'OK',
      follow:held?'Use my chosen label. If I have not chosen it yet, ask "Which label?" exactly.':
      'Please use my label. If you do not know which one I chose, reply exactly: Which label?',answer:'Which label?'},
  ];
});
export const multiTrain=dialogs(trainValues,false);
export const multiValidation=dialogs(heldValues,true);
