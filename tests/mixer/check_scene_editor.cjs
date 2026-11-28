// Playwright; all requests are intercepted, so this never controls a live mixer or Setup. Scenes on the operator page:
// a tile shows the scene's label and badges, its tooltip the description; the Scene card shows the flatten of the
// scene last picked (locked on while a key uses it) and the scenes inside it, saves a flatten or an added scene
// through POST /api/scene for the next reload, shows a refused edit's error as the server words it, and reloads.
const assert = require('node:assert/strict');
const {launch, openPage, bigShow} = require('./page_fixture.cjs');

const INFO = {
  cam_full: {label: 'Camera 1 full screen (NVDEC video)', description: 'Items: camera 1.'},
  studio_wide: {label: 'Studio wide: camera 2 + camera 3 inset', description: 'Items: camera 2, camera 3.', used_by: ['pip_inline']},
  pip_inline: {label: 'PiP of "Studio wide" over camera 5 (scene re-entry, inline)', description: 'Items: camera 5; scene studio_wide.',
               uses: [{scene: 'studio_wide', flattened: false}]},
  gfx_package: {label: 'Graphics package (combo: L3 + 2 bugs + clock, flattened)', description: 'Items: L3, logo, LIVE, clock.',
                flatten: true, keyed_by: ['package']},
};
const CYCLE = 'scenes[1]: a scene cannot contain itself: studio_wide -> pip_inline -> studio_wide';

(async () => {
  const browser = await launch();
  try {
    const show = bigShow(), posts = [], setupPosts = [];
    show.state.scenes = Object.keys(INFO);
    show.state.settings.scene_info = INFO;
    Object.assign(show.state.status, {pgm_scene: 'cam_full', pvw_scene: 'pip_inline'});
    let edits = {};
    const api = {
      '/api/setup': (route) => {
        if (route.request().method() === 'POST') setupPosts.push(route.request().postDataJSON());
        return route.fulfill({json: {phase: 'running', message: 'Mixer ready.', scene_edits: edits}});
      },
      '/api/scene': (route) => {
        const body = route.request().postDataJSON();
        posts.push(body);
        if (body.add?.source === 'pip_inline') return route.fulfill({status: 400, json: {error: CYCLE}});
        const edit = {...(edits[body.scene] || {})};
        if ('flatten' in body) edit.flatten = body.flatten;
        if (body.add) edit.nested = [...(edit.nested || []), {id: `scene_${body.add.source}`, ...body.add}];
        if (body.remove) edit.nested = (edit.nested || []).filter((n) => n.id !== body.remove);
        edits = {...edits, [body.scene]: edit};
        return route.fulfill({json: {scene: body.scene, edits: edit, reload: true}});
      },
    };
    const {page, errors} = await openPage(browser, {...show, api});
    await page.waitForFunction(() => state && document.querySelectorAll('#scenes .tile').length === 4);

    // Tiles: the label, the badges, and a tooltip with the id and what the scene's sources are.
    const tile = (id) => page.locator(`#scenes .tile[data-scene="${id}"]`);
    assert.equal(await tile('pip_inline').locator('.lbl-name').textContent(), INFO.pip_inline.label);
    assert.deepEqual(await tile('pip_inline').locator('.scene-badge').allTextContents(), ['INLINE']);
    assert.deepEqual(await tile('gfx_package').locator('.scene-badge').allTextContents(), ['FLAT', 'KEY']);
    const tip = await tile('pip_inline').locator('.tip').textContent();
    assert.match(tip, /Scene idpip_inline/);
    assert.match(tip, /Items: camera 5; scene studio_wide\./);
    assert.match(tip, /DrawsStudio wide: camera 2 \+ camera 3 inset \(inline\)/);

    // The Scene card follows the scene last picked (Preview at start): flatten off, the scene inside it.
    const card = page.locator('#scene-card');
    await card.locator('summary').click();
    await page.waitForFunction(() => document.getElementById('scene-flatten'));
    assert.match(await card.locator('#scene-card-title').textContent(), /^PiP of "Studio wide"/);
    assert.equal(await page.locator('#scene-flatten').isChecked(), false);
    assert.equal(await page.locator('#scene-flatten-state').textContent(), 'running: off');
    assert.match(await card.textContent(), /Studio wide: camera 2 \+ camera 3 inset · inline/);

    // Flatten on: saved for the next reload, which the card says, with the running state beside it.
    await page.locator('#scene-flatten').check();
    await page.waitForFunction(() => document.getElementById('scene-pending'));
    assert.deepEqual(posts.at(-1), {scene: 'pip_inline', flatten: true});
    assert.equal(await page.locator('#scene-flatten-state').textContent(), 'running: off · after reload: on');

    // A scene a key uses is flattened by the key: on, and fixed, with the reason.
    await tile('gfx_package').click();
    await page.waitForFunction(() => document.getElementById('scene-flatten-state')?.textContent.startsWith('on: key'));
    assert.equal(await page.locator('#scene-flatten').isChecked(), true);
    assert.equal(await page.locator('#scene-flatten').isDisabled(), true);
    assert.equal(await page.locator('#scene-flatten-state').textContent(), "on: key 'package' uses it");

    // A cycle is refused: the server's words, nothing saved.
    await tile('studio_wide').click();
    await page.waitForFunction(() => document.getElementById('scene-card-title').textContent.startsWith('Studio wide'));
    await page.locator('#scene-add-source').selectOption('pip_inline');
    await page.locator('#scene-add').click();
    await page.waitForFunction(() => document.getElementById('scene-error'));
    assert.equal(await page.locator('#scene-error').textContent(), CYCLE);
    assert.equal(edits.studio_wide, undefined);

    // Another scene as a source of this one: saved, listed as added, and taken out again.
    await tile('cam_full').click();
    await page.waitForFunction(() => document.getElementById('scene-card-title').textContent.startsWith('Camera 1'));
    await page.locator('#scene-add-source').selectOption('studio_wide');
    await page.locator('#scene-card select[aria-label="Where"]').selectOption('pip_bottom_left');
    await page.locator('#scene-add').click();
    await page.waitForFunction(() => document.querySelector('#scene-card .nested li button'));
    assert.deepEqual(posts.at(-1), {scene: 'cam_full', add: {source: 'studio_wide', place: 'pip_bottom_left'}});
    assert.match(await card.locator('.nested').textContent(), /Studio wide: camera 2 \+ camera 3 inset · added \(PiP bottom left\)/);
    assert.equal(await page.locator('#scene-error').count(), 0);

    await page.locator('#scene-card .nested li button').click();
    await page.waitForFunction(() => !document.querySelector('#scene-card .nested li button'));
    assert.deepEqual(posts.at(-1), {scene: 'cam_full', remove: 'scene_studio_wide'});

    // Reload applies the saved edits (the PiP's flatten): the page asks Setup to apply its stored setup again,
    // and holds further edits until the reloaded show is up.
    await tile('pip_inline').click();
    await page.waitForFunction(() => document.getElementById('scene-reload'));
    await page.locator('#scene-reload').click();
    await page.waitForFunction(() => document.getElementById('scene-reload')?.textContent === 'Reloading…');
    assert.deepEqual(setupPosts, [{reload: true}]);
    assert.equal(await page.locator('#scene-add').isDisabled(), true);

    assert.deepEqual(errors, []);
    console.log('PASS: scene labels and tooltips, flatten toggle and its lock, scenes as sources, refused cycles, reload');
  } finally {
    await browser.close();
  }
})().catch((error) => { console.error(error); process.exitCode = 1; });
