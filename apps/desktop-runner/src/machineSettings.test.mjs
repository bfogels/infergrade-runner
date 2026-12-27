import test from 'node:test';
import assert from 'node:assert/strict';
import {machineNameController} from './machineSettings.js';
const tick=()=>new Promise(resolve=>setImmediate(resolve));
test('a late name response cannot overwrite another paired machine',async()=>{
 const pending=[];const states=[];
 const controller=machineNameController({read:()=>new Promise(resolve=>pending.push(resolve)),save:()=>assert.fail('unexpected save'),apply:s=>states.push(s)});
 controller.setConnectionKey('runner_old|https://api.infergrade.com');
 controller.setConnectionKey('runner_new|https://api.infergrade.com');
 pending[1]({runner_id:'runner_new',label:'Study Mac'});await tick();
 pending[0]({runner_id:'runner_old',label:'Old private name'});await tick();
 assert.equal(states.at(-1).name,'Study Mac');
 controller.setConnectionKey('');assert.equal(states.at(-1).name,'');
});
test('failed save keeps the confirmed name and allows retry',async()=>{
 const states=[];let fail=true;const saved=[];
 const controller=machineNameController({read:async()=>({runner_id:'runner_one',label:'Desk Mac'}),save:async label=>{saved.push(label);if(fail)throw new Error('Check connection');return{runner_id:'runner_one',label};},apply:s=>states.push(s)});
 controller.setConnectionKey('runner_one|api');await tick();
 await controller.save('  Study Mac  ');assert.equal(states.at(-1).name,'Desk Mac');assert.equal(states.at(-1).error,'Check connection');assert.equal(states.at(-1).busy,false);
 fail=false;await controller.save('Study Mac');assert.equal(states.at(-1).name,'Study Mac');assert.deepEqual(saved,['Study Mac','Study Mac']);
});
test('disconnect during a save clears private name and rejects late response',async()=>{
 let resolve;const states=[];const controller=machineNameController({read:async()=>({runner_id:'runner_one',label:'Desk Mac'}),save:()=>new Promise(r=>resolve=r),apply:s=>states.push(s)});
 controller.setConnectionKey('runner_one|api');await tick();const request=controller.save('Study Mac');controller.setConnectionKey('');resolve({runner_id:'runner_one',label:'Study Mac'});await request;assert.equal(states.at(-1).name,'');assert.equal(states.at(-1).busy,false);
});
test('invalid labels and wrong-machine responses never become confirmed names',async()=>{
 const states=[];let writes=0;const controller=machineNameController({read:async()=>({runner_id:'runner_other',label:'Private name'}),save:()=>{writes++;},apply:s=>states.push(s)});
 controller.setConnectionKey('runner_one|api');await tick();assert.equal(states.at(-1).name,'');assert.match(states.at(-1).error,/different machine/);
 for(const label of ['', 'x'.repeat(121), 'Bad\nName','Bad\u0085Name'])await controller.save(label);
 assert.equal(writes,0);assert.match(states.at(-1).error,/1–120/);
});
test('while another connection is saved, the name of this one stays, without an error and without a question',async()=>{
 const states=[];let other=false,reads=0;const controller=machineNameController({read:async()=>{reads++;return{runner_id:other?'runner_two':'runner_one',label:other?'Terminal Mac':'Desk Mac'};},save:()=>{reads=-1;},apply:s=>states.push(s),replaced:()=>other==='known'});
 controller.setConnectionKey('runner_one|api');await tick();
 // The answer can come before it is known that another connection is saved. Then the error goes when it is.
 other=true;await controller.refresh();assert.match(states.at(-1).error,/different machine/);controller.settle();assert.deepEqual([states.at(-1).name,states.at(-1).error],['Desk Mac','']);
 other='known';const before=reads;await controller.refresh();assert.equal(reads,before);
 // Or while the question is open.
 other=true;const asked=controller.refresh();other='known';await asked;assert.equal(states.at(-1).error,'');assert.equal(states.at(-1).busy,false);
 // A new name would go to the machine of the other connection. When this one is saved again, it can be changed.
 assert.equal(states.at(-1).held,true);await controller.save('Kitchen Mac');assert.notEqual(reads,-1);assert.equal(states.at(-1).name,'Desk Mac');
 other=false;controller.setConnectionKey('runner_one|api');assert.equal(states.at(-1).held,false);
 // Nothing new, nothing drawn: somebody may be writing in the field.
 const drawn=states.length;controller.setConnectionKey('runner_one|api');controller.settle();assert.equal(states.length,drawn);
});
