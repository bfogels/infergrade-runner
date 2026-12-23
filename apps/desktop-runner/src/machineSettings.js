import {renderPageComponent} from './desktopNavigation.js';
import {renderMachine} from './settingViews.js';
// replaced: another program has saved a different connection. An answer is about that one, and so would a new name be.
export function machineNameController({read,save,apply,replaced=()=>false}) {
  let key='', generation=0, name='', busy=false, error='', held=false;
  const emit=()=>{held=replaced();apply({key,name,busy,error,held});};
  async function request(label) {
    const own=++generation, owner=key; busy=true;error='';emit();
    try {
      const result=label===undefined?await read():await save(label);
      if(own!==generation||owner!==key)return;
      if(result?.runner_id!==owner.split('|')[0]||typeof result.label!=='string'||!result.label.trim()||[...result.label].length>120||/[\u0000-\u001f\u007f-\u009f]/.test(result.label))throw new Error('A different machine answered; retry this machine’s connection.');
      name=result.label;
    } catch(failure) { if(own===generation&&owner===key)error=replaced()?'':typeof failure==='string'?failure:failure.message||'Could not read or save the machine name.'; }
    finally {if(own===generation&&owner===key){busy=false;emit();}}
  }
  return {
    setConnectionKey(value){if(value===key){if(held!==replaced())emit();return;}key=value||'';++generation;name='';busy=false;error='';emit();if(key)request();},
    refresh(){if(key&&!busy&&!replaced())return request();},
    settle(){if(!error&&held===replaced())return;error='';emit();},
    save(label){if(!key||busy||replaced())return;const value=String(label).trim();if(!value||[...value].length>120||/[\u0000-\u001f\u007f-\u009f]/.test(value)){error='Use 1–120 characters without control characters.';emit();return;}return request(value);}
  };
}
export function initMachineSettings({invoke,onName=()=>{},replaced}){
 const panel=document.querySelector('[data-slot="machine"]');if(!panel)return null;
 panel.className='setting-row machine-name-setting';
 const emit=state=>renderPageComponent('settings','machine',state,renderMachine);
 emit({key:'',name:'',busy:false,error:''});
 const call=async(command,args)=>{const native=await invoke();if(!native)throw new Error('Open the desktop app to change this setting.');return native(command,args);};
 const controller=machineNameController({replaced,read:()=>call('desktop_machine_name'),save:label=>call('set_desktop_machine_name',{label}),apply:state=>{emit(state);onName(state.name,state.key);const input=panel.querySelector('input');if(!state.busy)input.value=state.name;document.querySelector('.desktop-machine>strong').textContent=state.name||'This machine';}});
 panel.onchange=event=>{if(event.target.matches('input'))controller.save(event.target.value);};
 panel.onsubmit=event=>{event.preventDefault();controller.save(panel.querySelector('input').value);};
 panel.onclick=event=>{if(event.target.matches('[data-retry]'))controller.refresh();};
 window.addEventListener('focus',()=>controller.refresh());
 return controller;
}
