// Playwright; all requests are intercepted, so this never controls a live mixer. Upstream keys on the operator page:
// keyed scenes are a filter group of their own from settings.scene_keys, their tiles and the AUX cells showing them
// carry the first key's badge and the number of keys, and the Scene keys card switches the keys of the Preview and
// Program scenes, fades them at its own rate and sets their opacity through mixer.item, by scene: a key's state
// belongs to its scene, whichever bus shows it.
const assert = require('node:assert/strict');
const {launch, openPage, bigShow} = require('./page_fixture.cjs');

const ALPHA = [
  {id: 'lower_third', kind: 'video', alpha_label: 'clip', layout: 'native', label: 'lower_third', width: 1016, height: 172, on_demand: false},
  {id: 'bug', kind: 'video', alpha_label: 'still', layout: 'still', label: 'bug', width: 152, height: 152, on_demand: false},
  {id: 'page_news', kind: 'browser', alpha_label: 'web', layout: 'native', label: 'page_news', width: 1920, height: 1080, on_demand: false},
];
const key = (id, source, alpha_label, z, extra = {}) => ({id, source, alpha_label, on: true, opacity: 1, z, ...extra});

// bigShow with upstream keys: every alpha_overlay scene keys the lower third and the bug, random_007 a page without
// an id, and Preview and Program both show keyed scenes.
function keyedShow() {
  const show = bigShow(), {state} = show;
  const scene_keys = Object.fromEntries(state.scenes.filter((id) => id.startsWith('alpha_overlay_'))
    .map((id) => [id, [key('lt', 'lower_third', 'clip', 1), key('bug', 'bug', 'still', 2)]]));
  scene_keys.random_007 = [key('', 'page_news', 'web', 1)];
  state.settings.scene_keys = scene_keys;
  state.settings.alpha_sources = ALPHA;
  state.settings.dsk_fade_seconds = 0.4;
  state.status.pgm_scene = 'alpha_overlay_247';
  // The status: alpha_overlay_230's bug is off, alpha_overlay_247's lower third is half way through a fade.
  state.scene_keys = {revision: 0, scenes: JSON.parse(JSON.stringify(scene_keys))};
  Object.assign(state.scene_keys.scenes.alpha_overlay_230[1], {on: false, level: 0});
  Object.assign(state.scene_keys.scenes.alpha_overlay_247[0], {on: false, level: 0.5, opacity: 0.8});
  return {...show, viewport: {width: 1280, height: 720}};
}

(async () => {
  const browser = await launch();
  try {
    const {page, errors, commands, sent} = await openPage(browser, keyedShow());
    await page.waitForFunction(() => state && !$('skeys-card').hidden);

    // The Keyed group comes from the data: random_007 is in it, though its name is a random scene's.
    const chips = await page.locator('#chips button').evaluateAll((all) => all.map((b) => b.textContent));
    assert.deepEqual(chips, ['All 256', 'Random 47', 'Grid 96', 'Fullscreen 32', 'PiP 48', 'Keyed 33']);
    await page.locator('#chips button', {hasText: 'Keyed'}).click();
    const tiles = () => page.locator('#scenes .tile').evaluateAll((all) => all.map((t) => [t.dataset.scene,
      t.querySelector('.skeys')?.textContent ?? null, t.classList.contains('keysoff')]));
    const listed = await page.evaluate(() => shownIds);
    assert.equal(listed.length, 33);
    assert.equal(listed.at(-1), 'random_007', 'the keyed scenes are listed together, by name');
    // The page of the tiles that has a scene.
    const showTile = (id) => page.evaluate((id) => { scenePage = Math.floor(shownIds.indexOf(id) / pageSize); renderScenes(); }, id);
    const tile = async (id) => { await showTile(id); return (await tiles()).find(([scene]) => scene === id); };
    assert.deepEqual(await tile('random_007'), ['random_007', 'WEB α', false]);
    assert.deepEqual(await tile('alpha_overlay_230'), ['alpha_overlay_230', 'CLIP α×2', false]);
    const tip = await page.locator('#scenes .tile[data-scene="alpha_overlay_230"] .skeys').getAttribute('title');
    assert.equal(tip, 'alpha_overlay_230: 2 upstream keys\nlt · lower_third · CLIP\nbug · bug · STILL · off');

    // The card: Preview's scene, then Program's, each key a switch and an opacity, its level under it.
    const rows = () => page.locator('#skeys .skeyrow').evaluateAll((all) => all.map((row) => [row.className, row.querySelector('b').textContent,
      ...[...row.querySelectorAll('.skey')].map((k) => [k.querySelector('.take').textContent, k.classList.contains('on'),
        k.querySelector('input').value, k.style.getPropertyValue('--lvl')])]));
    assert.deepEqual(await rows(), [
      ['skeyrow pvw', 'PVW · alpha_overlay_230', ['CLIP αlt', true, '100', '1'], ['STILL αbug', false, '100', '0']],
      ['skeyrow pgm', 'PGM · alpha_overlay_247', ['CLIP αlt', false, '80', '0.5'], ['STILL αbug', true, '100', '1']]]);
    assert.equal(await page.locator('#skeys-rate').textContent(), '12f', 'the show\'s key fade, 0.4 s at 30 fps');

    // A switch fades at the card's rate, Shift cuts; both name the scene, so a take in between cannot move them
    // to another scene's key of the same name.
    await Promise.all([sent(), page.locator('#skeys .pvw .skey .take').first().click()]);
    assert.deepEqual(commands.splice(0), [{command: 'item', scene: 'alpha_overlay_230', item: 'lt', on: false, fade_seconds: 0.4, curve: 'linear'}]);
    await page.locator('#skeys-rate').click();   // the next preset: half a second
    assert.equal(await page.locator('#skeys-rate').textContent(), '15f');
    await Promise.all([sent(), page.locator('#skeys .pgm .skey .take').first().click({modifiers: ['Shift']})]);
    assert.deepEqual(commands.splice(0), [{command: 'item', scene: 'alpha_overlay_247', item: 'lt', on: true, fade_seconds: 0, curve: 'linear'}]);
    await Promise.all([sent(), page.locator('#skeys .pgm .skey').nth(1).locator('.take').click()]);
    assert.equal(commands.splice(0)[0].fade_seconds, 0.5);
    // The rate is this browser's: kept over a reload.
    assert.equal(await page.evaluate(() => localStorage.getItem('avplumber.mixer.sceneKeyRate')), '0.5');

    // Opacity: the slider's value goes as the item's opacity.
    const slider = page.locator('#skeys .pgm .skey input').nth(1);
    await slider.focus();
    await Promise.all([sent(), slider.press('ArrowLeft')]);
    assert.deepEqual(commands.splice(0), [{command: 'item', scene: 'alpha_overlay_247', item: 'bug', opacity: 0.95}]);

    // A press on a slider that leaves its value as it was fires no change; its release still lets the card follow the
    // buses, wherever the pointer is let go. Preview's lower third is at 100 %, its thumb at the right end, so a press
    // there or past it keeps the value.
    const followsPreview = (scene) => page.evaluate((scene) => {
      state.status.pvw_scene = scene; renderSceneKeys();
      return [...document.querySelectorAll('#skeys .skeyrow b')].map((b) => b.textContent);
    }, scene);
    for (const [scene, off] of [['alpha_overlay_100', 0], ['alpha_overlay_101', 200]]) {
      const box = await page.locator('#skeys .pvw .skey input').first().boundingBox();
      await page.mouse.move(box.x + box.width - 2, box.y + box.height / 2);
      await page.mouse.down();
      await page.mouse.move(box.x + box.width - 2 + off, box.y + box.height / 2 - off);
      await page.mouse.up();
      assert.deepEqual(await followsPreview(scene), [`PVW · ${scene}`, 'PGM · alpha_overlay_247'], `released ${off}px off the thumb`);
    }
    assert.deepEqual(commands.splice(0), [], 'an unmoved slider sends nothing');

    const {state} = keyedShow();   // the same show, every key of Program's scene off: its tile dims
    state.scene_keys.scenes.alpha_overlay_247.forEach((k) => Object.assign(k, {on: false, level: 0}));
    await page.route('**/api/state', (route) => route.fulfill({json: state}));
    await showTile('alpha_overlay_247');
    await page.waitForFunction(() => document.querySelector('#scenes .tile[data-scene="alpha_overlay_247"]')?.classList.contains('keysoff'));
    assert.deepEqual(await tile('alpha_overlay_230'), ['alpha_overlay_230', 'CLIP α×2', false]);

    // AUX cells of keyed scenes carry the mark: Program and Preview, and the slots showing keyed scenes.
    await page.waitForFunction(() => document.querySelectorAll('#wall > .viewer')[1]?.querySelectorAll('.ovl .tag').length);
    const marks = await page.locator('#wall > .viewer').nth(1).locator('.ovl .tag').evaluateAll((all) => all
      .map((tag) => [tag.firstChild.textContent, tag.querySelector('.skeys')?.textContent ?? null]).filter(([, mark]) => mark));
    assert.deepEqual(marks, [['PGM · alpha_overlay_247', 'CLIP α×2'], ['PVW · alpha_overlay_230', 'CLIP α×2'],
      ['M2 · alpha_overlay_247', 'CLIP α×2'], ['M4 · random_007', 'WEB α']]);

    // A key without an id is listed, not switchable.
    await page.evaluate(() => { state.status.pvw_scene = 'random_007'; renderSceneKeys(); });
    const unnamed = page.locator('#skeys .pvw .skey');
    assert.equal(await unnamed.locator('.take').textContent(), 'WEB αpage_news');
    assert.equal(await unnamed.locator('.take').isDisabled(), true);
    assert.equal(await unnamed.locator('input').isDisabled(), true);

    // The card and the deck fit a 1280×720 window: nothing scrolls sideways, the card is inside the window.
    const fit = await page.evaluate(() => ({page: document.documentElement.scrollWidth - innerWidth,
      card: $('skeys-card').getBoundingClientRect().right <= innerWidth}));
    assert.deepEqual(fit, {page: 0, card: true});

    // One scene on both buses: one row, named for both.
    await page.evaluate(() => { state.status.pvw_scene = state.status.pgm_scene; renderSceneKeys(); });
    assert.deepEqual((await rows()).map((r) => r.slice(0, 2)), [['skeyrow pgm', 'PGM · PVW · alpha_overlay_247']]);

    // A show without upstream keys: no card, no marks; a mixer that lists none keeps the demo's overlay family together.
    const plain = await openPage(browser, bigShow());
    await plain.page.waitForFunction(() => state && scenes.length);
    assert.equal(await plain.page.locator('#skeys-card').isHidden(), true);
    assert.equal(await plain.page.locator('.skeys').count(), 0);
    assert.match(await plain.page.locator('#chips').textContent(), /Keyed 32/);
    assert.deepEqual([...errors, ...plain.errors], []);
    console.log('PASS: keyed scenes group, tile and AUX key marks, and the Scene keys card');
  } finally {
    await browser.close();
  }
})().catch((error) => { console.error(error); process.exit(1); });
