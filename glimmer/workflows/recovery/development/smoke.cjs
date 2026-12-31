const {chromium}=require(process.argv[2])
const assert=require('node:assert/strict')
const report=require('../selector-cuda/report.json').scores
const {pathToFileURL}=require('node:url')
;(async()=>{
 const b=await chromium.launch({executablePath:process.argv[3],args:['--disable-gpu']})
 try{
 for(const width of [340,728]){
 const p=await b.newPage({viewport:{width,height:750}})
 const errors=[]
 p.on('pageerror',e=>errors.push(e.message))
 await p.goto(pathToFileURL(__dirname+'/../../whiteboard/glimmer-research/ranking-cuda.html').href)
 const options=await p.locator('option').evaluateAll(all=>all.map(o=>o.value))
 assert(options.includes('long-4032'))
 for (const key of options){
 await p.selectOption('select',key)
 const expected=[]
 for (const q of ['w4d3','w6d5'])for(const engine of ['cuda','plain','native','python']){
 const row=report[q][engine]
 const pair=row.changes[key]||[0,0]
 expected.push(row.step2.prefix-row.raw.prefix-pair[1]+pair[0])
 }
 assert.deepEqual((await p.locator('.val').allTextContents()).map(Number),expected)
 assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
 }
 assert.deepEqual(errors,[])
 console.log(width,await p.evaluate(()=>document.body.offsetHeight),options.length,'views passed')
 }
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
