// Check index.html: formula syntax, duplicate ids, dead links, section structure. Usage: npm run check
const fs=require('fs'),katex=require('katex');let h=fs.readFileSync(require('path').join(__dirname,'..','index.html'),'utf8');
const cut=h.indexOf('<script src="https://cdnjs');let b=h.slice(h.indexOf('<body>'),cut).replace(/<style>[\s\S]*?<\/style>/g,'');
b=b.replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&amp;/g,'&');
let n=0,bad=0;const run=(t,d)=>{n++;try{const w=[];katex.renderToString(t,{displayMode:d,throwOnError:true,strict:(c,m)=>{w.push(c+': '+m);return'ignore'}});if(w.length){console.log('WARN',w[0],'|',t.slice(0,90))}}catch(e){bad++;console.log('ERR',e.message.slice(0,150),'|',t.slice(0,100))}};
let r=b.replace(/\$\$([\s\S]*?)\$\$/g,(m,t)=>{run(t,true);return''});r=r.replace(/\$([^$]*?)\$/g,(m,t)=>{if(/<\/?[a-z]/.test(t)){bad++;console.log('TAG IN MATH',t.slice(0,80))}run(t,false);return''});
console.log('formulas',n,'errors',bad,'leftover $',(r.match(/\$/g)||[]).length);
const ids=[...h.matchAll(/ id="([^"]+)"/g)].map(x=>x[1]),dup=ids.filter((x,i)=>ids.indexOf(x)!==i);console.log('dup ids',dup);
const hr=[...h.matchAll(/href="#([^"]+)"/g)].map(x=>x[1]);console.log('dead links',[...new Set(hr.filter(x=>!ids.includes(x)))]);
const us=h.split('<section class="u"').slice(1);us.forEach(u=>{const id=u.match(/id="([^"]+)"/)[1];const m=['class="key"','class="eg"','class="trap"','<details>'].filter(k=>!u.includes(k));if(m.length)console.log(id,'missing',m);for(const k of u.split('class="key"').slice(1)){const d=(k.split('</dl>')[0].match(/<dt>/g)||[]).length;if(d!==5)console.log(id,'dt',d)}});
console.log('units',us.length,'keys',(h.match(/class="key"/g)||[]).length,'answers',[1,2,3,4].map(a=>(h.match(new RegExp('data-a="'+a+'"','g'))||[]).length));
const emoji=h.match(/\p{Extended_Pictographic}/gu);console.log('emoji',emoji);
if(bad||dup.length||hr.some(x=>!ids.includes(x)))process.exit(1);
