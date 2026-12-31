const {chromium}=require(process.argv[2])
const assert=require('node:assert/strict')
const {pathToFileURL}=require('node:url')
const fs=require('node:fs')
;(async()=>{
 const browser=await chromium.launch({executablePath:process.argv[3],args:['--disable-gpu']})
 const lines=fs.readFileSync(__dirname+'/recount.log','utf8').split('\n').map(s=>s.split(' '))
 try{
 for(const width of [340,390,728]){
 const p=await browser.newPage({viewport:{width,height:900}})
 const errors=[]
 p.on('pageerror',e=>errors.push(e.message))
 p.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())})
 p.setDefaultTimeout(3500)
 await p.goto(pathToFileURL(__dirname+'/../../whiteboard/glimmer-research/real-pilot.html').href)
 let maxHeight=0
 for(const mode of ['greedy_prefix','sampled_label_agreement']){
 await p.selectOption('#mode',mode)
 for(const depth of ['3','5','15']){
 await p.selectOption('#depth',depth)
 const arms=['bf16','raw_int8','int8','original','q4_k']
 const counts=await p.locator('main b').allInnerTexts()
 for(const [i,k] of arms.entries()){
 const rows=lines.filter(s=>s[1]===mode&&s[2]===depth&&s[3]===k)
 assert.equal(rows.length,2)
 assert.equal(counts[i],rows.map(r=>(Number(r[4])/32).toFixed(2)).join('\n'))
 }
 assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true)
 maxHeight=Math.max(maxHeight,await p.evaluate(()=>document.body.offsetHeight))
 }}
 assert.deepEqual(errors,[])
 console.log(width,maxHeight,'all six views match recount')
 await p.close()
 }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
