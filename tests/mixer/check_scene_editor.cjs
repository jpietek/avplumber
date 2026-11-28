// Playwright; all requests are intercepted, so this never controls a live mixer or Setup. Scenes on the operator page:
// a tile shows the scene's label and badges, its tooltip the description and what the badges mean; the Scene card
// (the Scene button or I) is a popover at the selected scene's tile with the scene's words, its flatten (locked on
// while a key uses it, naming the key), what uses it, what it contains by kind, and the scenes to add as its
// sources, grouped by how they are drawn, those that would contain it refused with the path. It saves a flatten or
// an added scene through POST /api/scene for the next reload, shows a refused edit's error as the server words it,
// and reloads. Escape and a press outside close it; a tile shows its own scene in it; ? explains scene re-entry.
const assert = require('node:assert/strict');
const {launch, openPage, bigShow} = require('./page_fixture.cjs');

const INFO = {
  cam_full: {label: 'Camera 1 full screen (NVDEC video)', description: 'Items: camera 1.', items: [{source: 'cam1'}]},
  studio_wide: {label: 'Studio wide: camera 2 + camera 3 inset', description: 'Items: camera 2, camera 3.', used_by: ['pip_inline'],
                items: [{source: 'cam2'}, {id: 'inset', source: 'cam3'}]},
  pip_inline: {label: 'PiP of "Studio wide" over camera 5 (scene re-entry, inline)', description: 'Items: camera 5; scene studio_wide.',
               uses: [{scene: 'studio_wide', flattened: false}], items: [{source: 'cam5'}, {id: 'pip', source: 'studio_wide'}]},
  gfx_package: {label: 'Graphics package (combo: L3 + 2 bugs + clock, flattened)', description: 'Items: L3, logo, LIVE, clock.',
                flatten: true, keyed_by: ['package'],
                items: [{id: 'l3', source: 'gfx_l3'}, {id: 'page', source: 'gfx_page'}, {id: 'logo', source: 'gfx_logo'}]},
};
// What the server says of an edit the page cannot foresee: a flattened scene inside a flattened one.
const REFUSED = 'scenes[2]: a flattened scene cannot contain a flattened scene: gfx_package';

(async () => {
  const browser = await launch();
  try {
    const show = bigShow(), posts = [], setupPosts = [];
    show.state.scenes = Object.keys(INFO);
    show.state.settings.scene_info = INFO;
    // The package's items by kind: an alpha clip, a browser page; the cameras are video inputs.
    Object.assign(show.state.settings, {
      inputs: [...['cam1', 'cam2', 'cam3', 'cam5', 'gfx_l3', 'gfx_logo'].map((id) => [id, 'video']), ['gfx_page', 'browser']],
      alpha_sources: [{id: 'gfx_l3', kind: 'video', alpha_label: 'clip'}, {id: 'gfx_logo', kind: 'video', alpha_label: 'seq'},
                      {id: 'gfx_page', kind: 'browser', alpha_label: 'web'}],
      dsk_keys: [{id: 'package', source: 'gfx_package', label: 'Graphics package (combo)'}]});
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
        if (body.add?.source === 'gfx_package') return route.fulfill({status: 400, json: {error: REFUSED}});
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
    assert.match(tip, /INLINEdraws another scene inline/);
    assert.match(await tile('gfx_package').locator('.tip').textContent(), /FLATflattened: .*KEYa key shows this scene/);

    // The Scene card follows the scene last picked (Preview at start), at its tile: flatten off, what it contains.
    const card = page.locator('#scene-card'), open = page.locator('#scene-card-open');
    assert.equal(await card.isVisible(), false);
    await open.click();
    await page.waitForFunction(() => document.getElementById('scene-flatten'));
    assert.equal(await open.getAttribute('aria-expanded'), 'true');
    assert(await tile('pip_inline').evaluate((t) => t.classList.contains('carded')), 'the card is at the selected tile');
    assert.match(await card.locator('#scene-card-title').textContent(), /^PiP of "Studio wide"/);
    assert.equal(await card.locator('.sid').textContent(), 'scene id pip_inline');
    assert.equal(await page.locator('#scene-flatten').isChecked(), false);
    assert.equal(await page.locator('#scene-flatten').getAttribute('role'), 'switch');
    assert.equal(await page.locator('#scene-flatten-state').textContent(), 'Off');
    const kinds = (locator) => locator.evaluateAll((all) => all.map((li) => [li.querySelector('span').textContent, li.querySelector('small')?.textContent ?? '']));
    assert.deepEqual(await kinds(card.locator('.items li')), [['cam5', ''], ['Studio wide: camera 2 + camera 3 inset', 'inline']]);
    assert.match(await card.textContent(), /Used byNothing: no key and no other scene uses it\./);
    assert.match(await card.textContent(), /applies when the show reloads/);

    // ? explains scene re-entry and the badges and icons.
    await card.locator('button[aria-label^="How scenes inside scenes work"]').click();
    await page.waitForFunction(() => document.getElementById('scene-help'));
    const help = await page.locator('#scene-help').textContent();
    assert.match(help, /^Scene re-entry: a scene can be a source of another scene/);
    for (const word of ['INLINE', 'FLAT', 'KEY', 'browser page', 'flattened scene', 'downstream key']) assert(help.includes(word), `help: ${word}`);
    await card.locator('button[aria-label^="How scenes inside scenes work"]').click();
    await page.waitForFunction(() => !document.getElementById('scene-help'));

    // Flatten on: saved for the next reload, which the card says beside its button, with the running state.
    await page.locator('#scene-flatten').check();
    await page.waitForFunction(() => document.getElementById('scene-pending'));
    assert.deepEqual(posts.at(-1), {scene: 'pip_inline', flatten: true});
    assert.equal(await page.locator('#scene-flatten-state').textContent(), 'Off now · on after reload');
    assert.match(await page.locator('#scene-pending').textContent(), /Saved\. Reload show applies it: the show restarts, a few seconds without output\.Reload show/);

    // A scene a key uses is flattened by the key: on, and fixed, naming the key; the key is listed as a user. The
    // card stays open and moves to the tile picked. Its items by kind: an alpha clip, a browser page, an alpha sequence.
    await tile('gfx_package').click();
    await page.waitForFunction(() => document.getElementById('scene-flatten-state')?.textContent.startsWith('On · locked'));
    assert(await tile('gfx_package').evaluate((t) => t.classList.contains('carded')));
    assert.equal(await page.locator('#scene-flatten').isChecked(), true);
    assert.equal(await page.locator('#scene-flatten').isDisabled(), true);
    assert.equal(await page.locator('#scene-flatten-state').textContent(), 'On · locked: key “Graphics package” uses it');
    assert.match(await card.locator('.uses').textContent(), /Key “Graphics package”downstream key/);
    assert.deepEqual(await kinds(card.locator('.items li')), [['gfx_l3', 'clip α'], ['gfx_page', 'web α'], ['gfx_logo', 'seq α']]);
    assert.deepEqual(await card.locator('.items li svg').evaluateAll((all) => all.map((s) => s.innerHTML.length > 0)), [true, true, true]);

    // A scene that would contain this one is refused before it is sent, with the path; the scenes it may take are
    // grouped by how they are drawn. One the server refuses: its words, nothing saved.
    await tile('studio_wide').click();
    await page.waitForFunction(() => document.getElementById('scene-card-title').textContent.startsWith('Studio wide'));
    assert.match(await card.locator('.uses').textContent(), /PiP of "Studio wide" over camera 5 \(scene re-entry, inline\)inline/);
    const option = (value) => page.locator(`#scene-add-source option[value="${value}"]`);
    assert.equal(await option('pip_inline').isDisabled(), true);
    assert.match(await option('pip_inline').textContent(), /\(studio_wide → pip_inline → studio_wide\)$/);
    assert.deepEqual(await page.locator('#scene-add-source optgroup').evaluateAll((all) => all.map((g) => g.label)),
                     ['Flattened: drawn as one picture', 'Inline: its items become layers here', 'Refused: it contains this scene']);
    await page.locator('#scene-add-source').selectOption('gfx_package');
    await page.locator('#scene-add').click();
    await page.waitForFunction(() => document.getElementById('scene-error'));
    assert.equal(await page.locator('#scene-error').textContent(), REFUSED);
    assert.equal(edits.studio_wide, undefined);

    // Another scene as a source of this one: saved, listed as added, and taken out again. Added, it closes a cycle
    // the other way: Studio wide may no longer take Camera 1.
    await tile('cam_full').click();
    await page.waitForFunction(() => document.getElementById('scene-card-title').textContent.startsWith('Camera 1'));
    await page.locator('#scene-add-source').selectOption('studio_wide');
    await page.locator('#scene-card select[aria-label="Where"]').selectOption('pip_bottom_left');
    await page.locator('#scene-add').click();
    await page.waitForFunction(() => document.querySelector('#scene-card .items li.added button'));
    assert.deepEqual(posts.at(-1), {scene: 'cam_full', add: {source: 'studio_wide', place: 'pip_bottom_left'}});
    assert.match(await card.locator('.items li.added').textContent(), /^Studio wide: camera 2 \+ camera 3 inset.*added · PiP bottom left$/);
    assert.equal(await page.locator('#scene-error').count(), 0);
    await tile('studio_wide').click();
    await page.waitForFunction(() => document.getElementById('scene-card-title').textContent.startsWith('Studio wide'));
    assert.match(await option('cam_full').textContent(), /\(studio_wide → cam_full → studio_wide\)$/);
    await tile('cam_full').click();
    await page.waitForFunction(() => document.getElementById('scene-card-title').textContent.startsWith('Camera 1'));

    await page.locator('#scene-card .items li.added button').click();
    await page.waitForFunction(() => !document.querySelector('#scene-card .items li.added'));
    assert.deepEqual(posts.at(-1), {scene: 'cam_full', remove: 'scene_studio_wide'});

    // Escape closes the card and gives the focus to its button; I opens it again; a press outside closes it.
    await page.locator('#scene-card button[aria-label="Close (Escape)"]').focus();
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => document.getElementById('scene-card').hidden);
    assert.equal(await page.evaluate(() => document.activeElement.id), 'scene-card-open');
    await page.keyboard.press('i');
    await page.waitForFunction(() => !document.getElementById('scene-card').hidden);
    await page.mouse.click(5, 5);
    await page.waitForFunction(() => document.getElementById('scene-card').hidden);
    await page.keyboard.press('i');
    await page.waitForFunction(() => !document.getElementById('scene-card').hidden);

    // Reload applies the saved edits (the PiP's flatten): the page asks Setup to apply its stored setup again,
    // and holds further edits until the reloaded show is up.
    await tile('pip_inline').click();
    await page.waitForFunction(() => document.getElementById('scene-reload'));
    await page.locator('#scene-reload').click();
    await page.waitForFunction(() => document.getElementById('scene-reload')?.textContent === 'Reloading…');
    assert.deepEqual(setupPosts, [{reload: true}]);
    assert.equal(await page.locator('#scene-add').isDisabled(), true);

    assert.deepEqual(errors, []);
    console.log('PASS: scene labels, tooltips and badge help, the Scene card at its tile, flatten switch and its lock, used by, contents by kind, scenes as sources, cycles refused with the path, server refusals, reload, Escape, I and a press outside');
  } finally {
    await browser.close();
  }
})().catch((error) => { console.error(error); process.exitCode = 1; });
