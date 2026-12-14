// csv.writer uses CRLF and leaves the decimal point on integral floats.
export function decimal(n, places) {
  const scale=10**places;
  let value=n.toFixed(places);
  if(Math.abs(n*scale%1)===.5 && Number.isInteger(n*2**(places+1))){
    const floor=Math.floor(n*scale);
    value=((floor+Math.abs(floor%2))/scale).toFixed(places);
  }
  return value.replace(/(\.\d*?[1-9])0+$|\.0+$/,(_,part)=>part||'.0');
}
export function csv(rows){
  const escape=value=>{
    const s=String(value);
    return /[",\r\n]/.test(s)?'"'+s.replaceAll('"','""')+'"':s;
  };
  return rows.map(row=>row.map(escape).join(',')+'\r\n').join('');
}

