import {readFileSync} from 'node:fs';
import {run} from './suite.js';
const data = JSON.parse(readFileSync(new URL('golden.json',import.meta.url)));
const results = run(data);
for (const {name,errors} of results) {
  console.log(errors.length ? 'FAIL' : 'PASS',name,errors.length || '');
  if (errors.length) {
    console.log(errors.join('\n'));
    process.exitCode = 1;
  }
}
console.log(results.length,'groups;',Object.values(data.runs).reduce((n,r)=>
  n+r.expected.frames.length,0),'monitor frames');
