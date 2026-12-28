// Checks of page logic that Python cannot reach: node --test smoke.mjs
// They run the script text the page is served with, not a copy of it.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const page = readFileSync(new URL('tapo/web/live.html', import.meta.url), 'utf8');

function section(from, to) {
  const start = page.indexOf(from), end = page.indexOf(to, start);
  assert.ok(start >= 0 && end > start, 'live.html no longer has the section ' + from);
  return page.slice(start, end);
}

// A camera's sound, driven through the two things a person can do: listen and mute.
function listener(responses) {
  const opened = [], notices = [], contexts = [];
  const settle = () => new Promise(done => setImmediate(done));
  class AudioContext {
    constructor() { this.closed = false; contexts.push(this); }
    createGain() { return {gain: {value: 0}, connect: next => next}; }
    createScriptProcessor() { return {connect: next => next}; }
    resume() {}
    close() { this.closed = true; }
  }
  const fetch = (url, {signal}) => {
    opened.push({url, signal});
    return Promise.resolve((responses.shift() || endless)(signal));
  };
  const waits = [];
  const setVolume = new Function('AudioContext', 'fetch', 'notice', 'setTimeout',
    section('function listen(tile)', '// --- pan / tilt ---') + 'return setVolume;')(
    AudioContext, fetch, text => notices.push(text), next => waits.push(next));
  const tile = {cam: {id: 'cam 1', name: 'Door'}};
  return {
    tile, opened, notices, contexts,
    set: async (volume, muted) => { setVolume(tile, volume, muted); for (let i = 0; i < 9; i++) await settle(); },
    later: async () => { waits.splice(0).forEach(next => next()); for (let i = 0; i < 9; i++) await settle(); },
  };
}
const refused = () => ({ok: false, status: 503, body: null});
const ends = () => ({ok: true, body: {getReader: () => ({read: async () => ({done: true})})}});
const endless = signal => ({ok: true, body: {getReader: () => ({
  read: () => new Promise((_, fail) => signal.addEventListener('abort', () => fail(new Error('aborted')))),
})}});

test('a click that changes a button\'s icon stays a click on that button', () => {
  const shared = readFileSync(new URL('tapo/web/shared.js', import.meta.url), 'utf8');
  const element = () => ({
    children: [], dataset: {}, attributes: {}, parent: null,
    setAttribute(name, value) { this.attributes[name] = value; },
    append(...nodes) { for (const node of nodes) { node.parent = this; this.children.push(node); } },
    replaceChildren(...nodes) { for (const node of this.children) node.parent = null; this.children = []; this.append(...nodes); },
    querySelector() { return this.children[0]?.children[0] ?? null; },
  });
  const document = {createElementNS: element, addEventListener() {}, querySelectorAll: () => []};
  const setIcon = new Function('document', 'addEventListener', shared + ';return setIcon;')(document, () => {});
  const button = element();
  setIcon(button, 'muted', 'Listen');
  const clicked = button.querySelector('use');
  setIcon(button, 'volume', 'Listening');
  assert.equal(clicked.attributes.href, '#i-volume');
  assert.equal(clicked.parent?.parent, button, 'the clicked drawing left the button');
});

test('a camera that refuses sound at first is asked again until it answers', async () => {
  const page = listener([refused, refused, endless]);
  await page.set(0.7, false);
  await page.later();
  await page.later();
  await page.later();
  assert.equal(page.opened.length, 3);
  assert.equal(page.notices.length, 1, 'one notice, not one per attempt');
  assert.equal(page.tile.audio.gain.gain.value, 0.7);
});

test('sound that ends by itself comes back', async () => {
  const page = listener([ends, endless]);
  await page.set(0.7, false);
  await page.later();
  assert.equal(page.opened.length, 2);
  assert.equal(page.notices.length, 0);
});

test('muting closes the connection and listening opens a new one', async () => {
  const page = listener([endless, endless]);
  await page.set(0.7, false);
  await page.set(0.4, false);
  assert.equal(page.opened.length, 1, 'the volume does not reconnect');
  await page.set(0.4, true);
  await page.later();
  assert.ok(page.opened[0].signal.aborted && page.contexts[0].closed);
  assert.equal(page.opened.length, 1, 'nothing reopens while muted');
  assert.equal(page.notices.length, 0);
  await page.set(0.4, false);
  assert.equal(page.opened.length, 2);
  assert.equal(page.opened[1].url, '/audio/cam%201');
});

// Grid: where the pictures go in windows of every shape.
const arrange = new Function(section('// --- grid layouts ---', '// One large 16:9 picture with') + 'return arrange;')();
const WINDOWS = [[2392, 1213], [3432, 1300], [1600, 820], [1200, 900], [700, 1100]];
function everyGrid(visit) {
  for (const [width, height] of WINDOWS) for (const fill of [false, true]) for (let count = 1; count <= 8; count++) {
    for (const [large, right] of [[0, false], [1, false], [1, true], [2, false], [2, true]]) {
      if (large && large >= count) continue;
      visit(arrange(count, large, width, height, fill, right), {width, height, fill, count, large, right},
        `${count} cameras, ${large} large${right ? ', mirrored' : ''}, ${width}x${height}${fill ? ', filled' : ''}`);
    }
  }
}

test('one to eight cameras: every picture is in the window and none covers another', () => {
  everyGrid((places, {width, height, count}, name) => {
    assert.equal(places.length, count, name);
    places.forEach((one, index) => {
      assert.ok(one.x > -0.5 && one.y > -0.5 && one.x + one.w < width + 0.5 && one.y + one.h < height + 0.5, name);
      for (const other of places.slice(index + 1)) {
        const across = Math.min(one.x + one.w, other.x + other.w) - Math.max(one.x, other.x);
        const down = Math.min(one.y + one.h, other.y + other.h) - Math.max(one.y, other.y);
        assert.ok(across < 0.5 || down < 0.5, name);
      }
    });
  });
});

test('the large pictures are the first ones, equal, and clearly larger than the rest', () => {
  everyGrid((places, {fill, large}, name) => {
    const sizes = places.map(place => place.w);
    for (const size of sizes.slice(0, large || sizes.length)) assert.ok(Math.abs(size - sizes[0]) < 0.5, name);
    for (const size of large ? sizes.slice(large) : []) assert.ok(size <= sizes[0] * 0.67, name);
    if (!fill) for (const place of places) assert.ok(Math.abs(place.w / place.h - 16 / 9) < 0.01, name);
  });
});

test('the window is used well: it touches two sides, and small pictures stay useful on a big screen', () => {
  everyGrid((places, {width, height, fill, large}, name) => {
    const right = Math.max(...places.map(place => place.x + place.w)), left = Math.min(...places.map(place => place.x));
    const bottom = Math.max(...places.map(place => place.y + place.h)), top = Math.min(...places.map(place => place.y));
    assert.ok(right - left > width - 1 || bottom - top > height - 1, name);
    if (fill) assert.ok(right - left > width - 1 && bottom - top > height - 1, name);
    if (large && width > 2000) assert.ok(Math.min(...places.map(place => place.w)) > 430, name);
  });
  assert.deepEqual(arrange(0, 0, 100, 100, false), [], 'no cameras yet');
});

test('mirrored, the large pictures change sides and nothing else about them changes', () => {
  let beside = 0;
  everyGrid((places, {width, height, fill, count, large, right}, name) => {
    if (!right) return;
    const plain = arrange(count, large, width, height, fill);
    places.forEach((place, index) => {
      assert.ok(Math.abs(place.w - plain[index].w) < 0.5 && Math.abs(place.y - plain[index].y) < 0.5, name);
    });
    const edge = Math.max(...places.slice(0, large).map(place => place.x + place.w));
    assert.ok(Math.abs(width - edge - Math.min(...plain.slice(0, large).map(place => place.x))) < 0.5, name);
    if (places[0].x - plain[0].x > 1) beside++;
    for (const group of [places.slice(0, large), places.slice(large)]) group.slice(1).forEach((place, index) => {
      if (Math.abs(place.y - group[index].y) < 0.5) assert.ok(place.x > group[index].x, name + ': left to right');
    });
  });
  assert.ok(beside > 20, 'in most wide windows it makes a difference');
});

// The Grid layouts in the top bar, with a clock that only moves when told to.
function gridChoices() {
  let now = 0, timers = [], keyboard = false;
  const element = () => Object.assign(new EventTarget(), {hidden: true, checked: true, contains: () => false});
  const button = Object.assign(element(), {parentNode: element()}), layouts = element();
  new Function('CAMS', 'document', 'gridLayout', 'performance', 'setTimeout', 'clearTimeout',
    section('// The layouts keep out of the way', '// Two cameras trade places'))(
    [1, 2, 3], {querySelector: what => what.includes(':focus-visible') ? keyboard : button}, layouts, {now: () => now},
    (run, wait, ...values) => { const timer = {at: now + wait, run: () => run(...values)}; timers.push(timer); return timer; },
    timer => { timers = timers.filter(other => other !== timer); });
  return {
    button, layouts,
    on: (target, ...events) => events.forEach(event => target.dispatchEvent(new Event(event))),
    keyboard: value => { keyboard = value; },
    shownAfter: ms => {
      for (const until = now + ms; ;) {
        const next = timers.filter(timer => timer.at <= until).sort((one, other) => one.at - other.at)[0];
        now = next ? next.at : until;
        if (!next) return !layouts.hidden;
        timers = timers.filter(timer => timer !== next);
        next.run();
      }
    },
  };
}

test('the layouts show for three seconds after a click on Grid, also under a resting mouse', () => {
  const page = gridChoices();
  assert.equal(page.shownAfter(5000), false, 'not before');
  page.on(page.button, 'click');
  assert.equal(page.shownAfter(2900), true);
  assert.equal(page.shownAfter(200), false);
  page.on(page.button, 'click');
  page.on(page.button.parentNode, 'pointerleave');
  assert.equal(page.shownAfter(2900), true, 'leaving does not cut it short');
  assert.equal(page.shownAfter(200), false);
});

test('the mouse on Grid brings the layouts back, and on them it keeps them', () => {
  const page = gridChoices(), label = page.button.parentNode;
  page.on(label, 'pointermove');
  page.shownAfter(50);
  page.on(label, 'pointerleave');
  assert.equal(page.shownAfter(1000), false, 'passing by is not asking');
  page.on(label, 'pointermove');
  assert.equal(page.shownAfter(200), true);
  page.on(label, 'pointerleave');
  assert.equal(page.shownAfter(200), true, 'time to cross the gap');
  page.on(page.layouts, 'pointerenter');
  assert.equal(page.shownAfter(60000), true);
  page.on(page.layouts, 'pointerleave');
  assert.equal(page.shownAfter(500), false);
  page.on(label, 'pointerleave');
  page.on(page.layouts, 'focusout');
  assert.equal(page.shownAfter(100), false, 'leaving never brings them up');
});

test('the keyboard keeps the layouts too, and Focus has none', () => {
  const page = gridChoices();
  page.keyboard(true);
  page.on(page.button, 'focusin');
  assert.equal(page.shownAfter(60000), true);
  page.keyboard(false);
  page.on(page.button, 'focusout');
  assert.equal(page.shownAfter(500), false);
  page.button.checked = false;
  page.on(page.button.parentNode, 'pointermove');
  assert.equal(page.shownAfter(200), false);
});

// Swapping cameras, with a server that accepts or refuses to save.
function gridOf(names, large, saves = true) {
  const CAMS = [...names].map(id => ({id})), sent = [], notices = [];
  const fetch = async (url, {body}) => { sent.push(JSON.parse(body).order.join('')); return {ok: saves}; };
  const page = new Function('CAMS', 'fetch', 'layout', 'notice', 'inFocus', 'stopPtzHolds', 'localStorage', 'document', 'LARGE', 'display',
    section('// Two cameras trade places', '// --- camera audio') + 'return {swapCameras, showLarge};')(
    CAMS, fetch, () => {}, text => notices.push(text), () => false, () => {}, {getItem: () => null, setItem() {}},
    {activeElement: null}, {same: 0, one: 1, two: 2}, {grid_layout: large});
  return {...page, sent, notices, order: () => CAMS.map(cam => cam.id).join(''), settle: () => new Promise(done => setImmediate(done))};
}

test('two cameras trade places, and the new order is saved', async () => {
  const page = gridOf('abcd', 'one');
  await page.swapCameras('a', 'c');
  assert.equal(page.order(), 'cbad');
  assert.deepEqual(page.sent, ['cbad']);
  await page.swapCameras('a', 'a');
  assert.equal(page.sent.length, 1, 'a camera on its own place changes nothing');
});

test('an order that cannot be saved goes back on screen too', async () => {
  const page = gridOf('abcd', 'one', false);
  await page.swapCameras('a', 'c');
  assert.equal(page.order(), 'abcd');
  assert.match(page.notices.join(), /could not be saved/);
  const both = [page.swapCameras('a', 'c'), page.swapCameras('b', 'd')];
  await Promise.all(both);
  assert.equal(page.order(), 'abcd', 'also after two quick ones');
});

test('"Show large" takes the large place; with two, two clicks choose both', async () => {
  const one = gridOf('abcd', 'one');
  for (const id of 'cb') { one.showLarge(id); await one.settle(); }
  assert.equal(one.order()[0], 'b');
  const two = gridOf('abcd', 'two');
  for (const id of 'cd') { two.showLarge(id); await two.settle(); }
  assert.deepEqual([...two.order().slice(0, 2)].sort(), ['c', 'd']);
});

test('eight pictures leave the page free connections, under either name of this PC', () => {
  for (const hostname of ['127.0.0.1', 'localhost']) {
    const own = 'http://' + hostname + ':8765';
    const src = new Function('CAMS', 'location', section('// A browser opens six connections', 'const clearDropTargets') + 'return src;')(
      [...'abcdefgh'].map(id => ({id})), {hostname, host: hostname + ':8765'});
    const names = [...'abcdefgh'].map(id => new URL(src(id, 'lo'), own).origin);
    assert.ok(names.filter(name => name === own).length <= 3, 'status, sound and saving need the others');
    assert.ok(names.filter(name => name !== own).length <= 6);
    assert.deepEqual([...new Set(names)].sort(), ['http://127.0.0.1:8765', 'http://localhost:8765']);
  }
});

// A live picture that stops: its <img> says nothing, so the page has to notice from /status.
function livePicture() {
  let now = 0;
  const document = {hidden: false}, asked = [];
  const page = new Function('document', 'performance', 'BLANK', 'src',
    section('let picturesAsked', 'function syncStreams') + 'return {syncStream, keepPicture};')(
    document, {now: () => now}, 'blank', (id, lane, ticket) => { asked.push(ticket); return id + '/' + lane + '/' + ticket; });
  const view = {cam: {id: 'cam1'}, img: {}, streaming: false};
  page.syncStream(view, 'lo', true);
  return {
    view, document, asked,
    // What /status says two seconds later: the camera's state, and how long ago this picture was sent something.
    poll: (state, sent) => { now += 2000; page.keepPicture(view, 'lo', state, sent === null ? {} : {[view.ticket]: sent}); },
    stop: () => page.syncStream(view, 'lo', false),
  };
}

test('a picture that ended is asked for again, under a new name, and the server hears why', () => {
  const page = livePicture(), first = page.view.ticket;
  page.poll('live', 0.1);
  page.poll('live', 0.1);
  page.poll('live', null);
  assert.equal(page.asked.length, 2);
  assert.notEqual(page.view.ticket, first);
  assert.ok(page.view.img.src.endsWith('&again=1'));
  page.poll('live', null);
  page.poll('live', null);
  assert.equal(page.asked.length, 2, 'the new one gets time to arrive');
  page.poll('live', null);
  assert.equal(page.asked.length, 3);
});

test('a picture that is sent nothing more is asked for again, but only while its camera is live', () => {
  const page = livePicture();
  for (const sent of [1, 3, 5, 7]) page.poll('live', sent);
  assert.equal(page.asked.length, 1);
  for (const state of ['stale', 'reconnecting', 'error']) for (let sent = 9; sent < 30; sent += 2) page.poll(state, sent);
  assert.equal(page.asked.length, 1, 'a camera without pictures has none to send');
  page.poll('live', 9);
  assert.equal(page.asked.length, 2);
});

test('pictures that arrive are left alone, whatever they show, and so are those nobody sees', () => {
  const page = livePicture();
  for (let poll = 0; poll < 500; poll++) page.poll('live', 0.1);
  assert.equal(page.asked.length, 1);
  page.stop();
  for (let poll = 0; poll < 9; poll++) page.poll('live', null);
  assert.equal(page.asked.length, 1);
  assert.equal(page.view.img.src, 'blank');
});

test('a camera that stopped sending reads Frozen, one that never sent anything Connecting', () => {
  const paintState = new Function(section('// "stale" is a camera', 'const zoomPill') + 'return paintState;')();
  const says = lane => {
    const node = {classList: {toggle: (_, on) => { node.bad = on; }}};
    paintState(node, lane);
    return node.hidden ? '' : node.textContent + (node.bad ? '!' : '');
  };
  assert.deepEqual([{state: 'live', frame_age: 0}, {state: 'stale', frame_age: 7.2}, {state: 'stale', frame_age: null},
    {state: 'connecting', frame_age: null}, {state: 'reconnecting', frame_age: 9}, {state: 'error', frame_age: 9}].map(says),
  ['', 'Frozen!', 'Connecting…', 'Connecting…', 'Reconnecting…', 'Offline!']);
});
