import { createTriggerWatch } from './vendor/triggers.js';
import { readFileSync } from 'node:fs';
const histories = JSON.parse(readFileSync(0,'utf8'));
let eventCount=0;
for (const [quarter,lag,prior,prices,expected] of histories) {
  const watch = createTriggerWatch();
  watch.evaluate('be',{start:quarter-900000, price:prior},quarter-60000);
  const events = [];
  for (const [bin,price] of prices.entries()) {
    for (const event of watch.evaluate('be',{start:quarter,price},quarter+(bin+1+lag)*60000)){
      events.push([Number(event.data.threshold || 0), bin+1]);
    }
  }
  events.sort((a,b)=>a[0]-b[0]);
  if (JSON.stringify(events)!==JSON.stringify(expected)) throw Error('Event mismatch '+quarter);
  eventCount+=events.length;
}
console.log(JSON.stringify({eligible_quarter_scenarios: histories.length, first_events:eventCount, all_events_equal:true}));
