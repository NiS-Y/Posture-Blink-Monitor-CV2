const status = document.querySelector('#status');
try {
  const {run} = await import('./suite.js');
  const data = await (await fetch('./golden.json')).json();
  const results = run(data);
  const failed = results.filter(r=>r.errors.length).length;
  status.textContent = (results.length-failed)+' / '+results.length+' passed · '+failed+' failed';
  for (const {name,errors} of results) {
    const row = document.createElement('article');
    const badge = document.createElement('strong');
    badge.textContent = errors.length ? 'FAIL' : 'PASS';
    row.append(badge,name);
    if (errors.length) {
      badge.className = 'failed';
      const pre = document.createElement('pre');
      pre.textContent = errors.join('\n');
      row.append(pre);
    }
    document.querySelector('#results').append(row);
  }
} catch (e) { status.textContent = 'Could not run tests. Open on localhost. '+e.message; }
