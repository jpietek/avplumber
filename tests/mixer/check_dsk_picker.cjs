// Playwright; all requests are intercepted, so this never controls a live mixer. The Keys panel over key slots:
// each key shows its source in a picker of the keyer's sources (settings.dsk_sources) that switches it with
// {command: "dsk", key, source}; the tally follows what the program showed (on_air, a fade's phase), with NO SRC
// for a key on air without a frame and SWAP while a switch waits; a combo key lists its items, each taken in and
// out with mixer.item; 12 keys page without a horizontal scroll; the strip counts the key-only sources once.
const assert = require('node:assert/strict');
const {launch, openPage, bigShow} = require('./page_fixture.cjs');

const ALPHA = [
  {id: 'page_lt', kind: 'browser', alpha_label: 'web', label: 'page_lt', width: 1920, height: 1080},
  {id: 'page_bug', kind: 'browser', alpha_label: 'web', label: 'page_bug', width: 304, height: 152},
  {id: 'gfx_ndi', kind: 'ndi', alpha_label: 'ndi', label: 'gfx_ndi', width: 1920, height: 1080},
  {id: 'lower3rd', kind: 'video', alpha_label: 'clip', label: 'lower3rd', width: 1920, height: 1080},
  {id: 'logo', kind: 'video', alpha_label: 'still', label: 'logo', width: 400, height: 200},
  {id: 'graphics', kind: 'scene', alpha_label: 'scene', label: 'Graphics', width: 1920, height: 1028},
  {id: 'not_pooled', kind: 'video', alpha_label: 'clip', label: 'not_pooled', width: 1920, height: 1080},
];
const POOL = ALPHA.slice(0, 6);

function keyShow() {
  const show = bigShow(), {state} = show;
  const key = (id, source, extra = {}) => ({id, source, on: false, phase: 'off', on_air: false, available: true, next_take: false,
                                            rate: null, all_rate: 0.4, ...extra});
  state.dsk = [
    key('lower_third', 'page_lt', {on: true, phase: 'on', on_air: true}),
    key('bug', 'page_bug', {on: true, phase: 'fading-in', on_air: true, opacity: 0.4}),
    key('ndi', 'gfx_ndi', {on: true, phase: 'off', available: false}),
    key('clip', 'lower3rd', {pending_source: 'logo'}),
    key('combo', 'graphics', {on: true, phase: 'on', on_air: true,
                              items: [{id: 'ticker', source: 'lower3rd', on: true}, {id: 'bug_right', source: 'logo', on: false}]}),
    ...Array.from({length: 7}, (_, i) => key(`extra_${i}`, 'logo')),
  ];
  Object.assign(state.settings, {alpha_sources: ALPHA, dsk_sources: POOL, dsk_max_keys: 16, dsk_keys: state.dsk.map((k) => ({id: k.id, source: k.source})),
                                 dsk_only_sources: {browser: 2, ndi: 1, scene: 1},
                                 source_counts: {...state.settings.source_counts, ndi: 3, alpha: ALPHA.length}});
  return show;
}

(async () => {
  const browser = await launch();
  try {
    const {page, errors, commands} = await openPage(browser, keyShow());
    await page.waitForFunction(() => document.querySelectorAll('#keys .key').length === 12);
    const boxes = page.locator('#keys .key');

    // Each key shows its source; the picker lists the keyer's sources only.
    const sources = await boxes.evaluateAll((all) => all.map((b) => b.querySelector('.ksrc .picker').textContent));
    assert.deepEqual(sources.slice(0, 5), ['page_lt', 'page_bug', 'gfx_ndi', 'lower3rd', 'Graphics']);
    await boxes.nth(2).locator('.ksrc .picker').click();
    const listed = await boxes.nth(2).locator('[role="option"]').evaluateAll((all) => all.map((li) => li.querySelector('b').textContent));
    assert.deepEqual(listed.sort(), POOL.map((s) => s.label).sort());
    await boxes.nth(2).locator('[role="option"]', {hasText: 'lower3rd'}).click();
    assert.deepEqual(commands.at(-1), {command: 'dsk', key: 'ndi', source: 'lower3rd'});

    // The tally is the rendered state: on air (red), fading (pulse); the take button keeps the target.
    await page.waitForFunction(() => document.querySelectorAll('#keys .key')[2].querySelector('.ksrc .picker').textContent === 'lower3rd');
    const tally = await boxes.evaluateAll((all) => all.slice(0, 5).map((b) => [b.classList.contains('air'), b.classList.contains('fading'),
      b.classList.contains('on'), [...b.querySelectorAll('.kb')].map((k) => k.textContent)]));
    assert.deepEqual(tally, [[true, false, true, []], [true, true, true, []], [false, false, true, ['NO SRC']],
                             [false, false, false, ['SWAP']], [true, false, true, []]]);

    // A combo key's items: their count on the card; a hover on it shows each a toggle that takes it in or out with
    // mixer.item, the key staying on air.
    assert.equal(await boxes.nth(4).locator('.kitems > .kit').textContent(), '1/2');
    const items = boxes.nth(4).locator('.kitems .tip .kit');
    assert.deepEqual(await items.evaluateAll((all) => all.map((b) => [b.textContent, b.getAttribute('aria-pressed')])),
                     [['ticker', 'true'], ['bug_right', 'false']]);
    await boxes.nth(4).locator('.kitems').hover();
    await items.nth(1).click();
    assert.deepEqual(commands.at(-1), {command: 'item', scene: 'graphics', item: 'bug_right', on: true});
    await page.waitForFunction(() => document.querySelectorAll('#keys .key')[4].querySelectorAll('.kitems .tip .kit')[1].getAttribute('aria-pressed') === 'true');

    // Twelve keys page within the panel.
    assert.ok(await page.locator('#keys').evaluate((k) => k.scrollWidth <= k.clientWidth + 1), 'the keys scroll sideways');
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'the page scrolls sideways');

    // The strip: key-only sources once, not again as browsers or NDI.
    const strip = await page.locator('#counts .txt').textContent();
    assert.match(strip, / · 38 browser · /);
    assert.match(strip, / · 2 NDI · /);
    assert.match(strip, / · 4 key sources · /);
    assert.deepEqual(errors, []);
    console.log('PASS: key source picker, rendered tally, NO SRC and SWAP, combo items, 12 keys paging, key-only counts');
  } finally {
    await browser.close();
  }
})().catch((error) => { console.error(error); process.exit(1); });
