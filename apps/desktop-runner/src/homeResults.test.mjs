import test from 'node:test';import assert from 'node:assert/strict';import {createHomeResultController,listenerConnectionMatches,renderHomeResults} from './homeResults.js';
const deferred=()=>{let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b});return{promise,resolve,reject};};
test('results require a saved connection and completed job; duplicate loads coalesce',async()=>{let calls=0,last;const pending=deferred();const c=createHomeResultController({fetchResults:()=>{calls++;return pending.promise},render:s=>last=s});c.setRun('run_a');await c.refresh();assert.equal(calls,0);c.setConnectionKey('runner|api');c.setRun('run_a');const load=c.refresh();await c.refresh();assert.equal(calls,1);assert.equal(last.busy,true);pending.resolve({run_id:'run_a',results:[]});await load;assert.equal(last.busy,false);assert.deepEqual(last.data.results,[]);});
test('disconnect and run switches discard in-flight results, including A to B to A',async()=>{let last;const waits=[];const c=createHomeResultController({fetchResults:()=>{const d=deferred();waits.push(d);return d.promise},render:s=>last=s});c.setConnectionKey('runner|api');c.setRun('run_a');const old=c.refresh();c.setRun('run_b');c.setRun('run_a');const fresh=c.refresh();waits[0].resolve({run_id:'run_a',results:[{result_id:'old'}]});await old;assert.equal(last.data,null);assert.equal(last.busy,true);waits[1].resolve({run_id:'run_a',results:[]});await fresh;assert.deepEqual(last.data.results,[]);c.setConnectionKey('');assert.equal(last.runId,'');assert.equal(last.data,null);assert.equal(c.isCurrent('run_a'),false);});
test('failed verification clears prior accepted data and malformed run ids cannot fetch',async()=>{let fail=false,last,calls=0;const c=createHomeResultController({fetchResults:async()=>{calls++;if(fail)throw Error();return{run_id:'run_a',results:[]}},render:s=>last=s});c.setConnectionKey('runner|api');c.setRun('run_a');await c.refresh();fail=true;await c.refresh();assert.equal(last.data,null);assert.equal(last.error,true);c.setRun('../bad');await c.refresh();assert.equal(calls,2);});

test("old listener completion is rejected after pairing changes",()=>{assert.equal(listenerConnectionMatches({connectionKey:"old"},"new"),false);assert.equal(listenerConnectionMatches({connectionKey:"old"},"old"),true);assert.equal(listenerConnectionMatches({connectionKey:""},""),false);assert.equal(listenerConnectionMatches(null,"new"),false);});
test('a poll asks quietly: a line that is there is not said again, and results that are here are kept',async()=>{
 const said=[];let answer=()=>({run_id:'run_a',results:[]}),calls=0;
 const c=createHomeResultController({fetchResults:async()=>{calls++;return answer();},render:s=>{const html=renderHomeResults(s);if(html!==said.at(-1))said.push(html);}});
 c.setConnectionKey('runner|api');c.setRun('run_a');said.length=0;
 await c.refresh({quiet:true});
 assert.deepEqual(said.map(html=>/role="status">([^<]+)/.exec(html)[1]),['Checking accepted results…','No accepted result is linked yet.']);
 await c.refresh({quiet:true});await c.refresh({quiet:true});assert.equal(said.length,2);assert.equal(calls,3);
 // One at a time, also when nobody is told.
 await Promise.all([c.refresh({quiet:true}),c.refresh({quiet:true})]);assert.equal(calls,4);
 answer=()=>{throw Error();};await c.refresh({quiet:true});await c.refresh({quiet:true});assert.equal(said.length,3);assert.match(said[2],/Could not read accepted results/);
 answer=()=>({run_id:'run_a',results:[{result_id:'r',title:'T',deployment_profile:'P',kind:'report'}]});await c.refresh({quiet:true});assert.match(said.at(-1),/Accepted by Hub\./);
 const before=calls;await c.refresh({quiet:true});await c.refresh({quiet:true});assert.equal(calls,before);assert.equal(said.length,4);
 // Pressing Retry shows that something is under way.
 answer=()=>{throw Error();};c.setRun('run_b');await c.refresh();said.length=0;const retry=c.refresh();assert.match(said[0],/disabled>Retry/);await retry;
});
