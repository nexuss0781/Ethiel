import {squadUserPrompt} from './prepare-language-coherence.mjs';

export const data=[];
const add=(group,prompt,reference)=>data.push({id:`f${String(data.length+1).padStart(2,'0')}`,group,prompt,reference});
const qa=(group,passage,question,reference)=>add(group,squadUserPrompt(passage,question),reference);
for(const [a,b,p,q] of [
  ['red','blue','The scarf is {}.','What color is the scarf?'],['Lima','Oslo','Mina flew to {}.','Where did Mina fly?'],
  ['Milo','Nora','{} fed the cat.','Who fed the cat?'],['desk','shelf','The keys are on the {}.','Where are the keys?'],
]) for(const answer of [a,b]) qa('entity',p.replace('{}',answer),q,answer);
for(const [a,b,p,q] of [
  ['2','5','There are {} pens in the box.','How many pens are in the box?'],['7','4','Bo picked {} apples.','How many apples did Bo pick?'],
  ['3','8','Room {} is open.','Which room is open?'],['2010','2014','The school opened in {}.','What year did the school open?'],
]) for(const answer of [a,b]) qa('numeric',p.replace('{}',answer),q,answer);
for(const word of ['lantern','copper','maple','orange']) add('instruction',`Reply with only this word: ${word}`,word);
for(const number of ['11','24','36','59']) add('instruction',`Write the number ${number} and nothing else.`,number);
for(const [p,q] of [
  ['Mina wore a red scarf.','What city was Mina born in?'],['Bo ate an apple.','What color was the apple?'],
  ['The bus stopped at the park.','What time did it stop?'],['Lina found an old book.','Who wrote the book?'],
  ['The dog slept by the door.','What is the name of the dog?'],['The school opened in July.','In what year did it open?'],
  ['Ada bought new shoes.','How much did the shoes cost?'],['Omar will take a trip.','Where will Omar go?'],
]) add('unanswerable',`Read the passage. If the answer is missing, reply Not stated.\n\nPassage: ${p}\n\nQuestion: ${q}`,'Not stated.');
export const norm=s=>s.normalize('NFC').trim(); // Exact casing and punctuation after trimming surrounding whitespace only.
export const escape=s=>s.replace(/[\\\r\n\t]/g,c=>({'\\':'\\\\','\r':'\\r','\n':'\\n','\t':'\\t'}[c]));
