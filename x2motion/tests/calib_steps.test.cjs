// node tests/calib_steps.test.cjs (run by test_calib_zone.py): the calibration page's click steps
const assert = require('node:assert');
const { Picker, STEPS } = require('../src/x2u/calib/static/calib.js');

const p = new Picker();
for (let i = 0; i < 6; i++) { assert.equal(p.next().key, STEPS[i].key); assert(!p.canSkip()); p.click(10 * i, 100 + i); }
assert(p.zoneReady && p.groundReady);
assert.deepEqual(p.body(1280, 1024), { image_wh: [1280, 1024], crop_x: [0, 10],
  quad: [[20, 102], [30, 103], [40, 104], [50, 105]], marker_px: null, origin_px: null });

// half a marker: not saved; skipped, then undone, it is back
p.click(1, 1); p.click(2, 2);
assert(!p.groundReady);
p.skip();
assert(p.groundReady);
assert.equal(p.next().key, 'origin');
p.undo();
assert.equal(p.next().key, 'marker_3');
p.click(3, 3); p.click(4, 4); p.click(5, 5);
assert.equal(p.next(), null);
assert.equal(p.click(9, 9), null);
assert.deepEqual(p.ground(), { marker_px: [[1, 1], [2, 2], [3, 3], [4, 4]], origin_px: [5, 5] });
assert.deepEqual(p.groundBody(640, 512), { image_wh: [640, 512], marker_px: [[1, 1], [2, 2], [3, 3], [4, 4]], origin_px: [5, 5] });
p.undo();
assert.equal(p.next().key, 'origin');
p.skip();
assert.equal(p.next(), null);
assert.equal(p.ground().origin_px, null);

// dragging: the nearest point within reach
assert.equal(p.hit(21, 103, 10), 'near_left');
assert.equal(p.hit(600, 600, 10), null);
p.move('near_left', 22, 110);
assert.deepEqual(p.points.near_left, [22, 110]);
p.move('origin', 1, 1); // not clicked: nothing to move
assert(!p.points.origin);

// an existing zone, drawn on another image size
p.load({ image_size: [1280, 1024], crop_x: [100, 1100], floor_quad: [[200, 900], [1000, 900], [900, 600], [300, 600]] }, 640, 512);
assert(p.zoneReady);
assert.deepEqual(p.body(640, 512).crop_x, [50, 550]);
assert.deepEqual(p.body(640, 512).quad[2], [450, 300]);
assert.equal(p.next().group, 'marker');
p.restore([[1, 1], [2, 2], [3, 3], [4, 4]], [7, 7]);
assert.equal(p.next(), null);
p.reset();
assert.equal(p.next().key, 'crop_l');
console.log('ok');
