import assert from "node:assert/strict";
import test from "node:test";

import {
  editCorner,
  nextParkingId,
  rectangleVertices,
  resizeSide,
  rotatePoints,
  translateShape,
} from "../parksight/ui/coordinate_editor.mjs";

const rectangle = [[10, 10], [30, 10], [30, 30], [10, 30]];
const close = (left, right, epsilon = 1e-8) => assert.ok(Math.abs(left - right) <= epsilon, `${left} != ${right}`);

test("drag draws a rectangle in either direction", () => {
  assert.deepEqual(rectangleVertices([50, 70], [20, 30]), [[20, 30], [50, 30], [50, 70], [20, 70]]);
  assert.deepEqual(rectangleVertices([20, 30], [50, 70]), [[20, 30], [50, 30], [50, 70], [20, 70]]);
});

test("space IDs remain unique when earlier rectangles were deleted", () => {
  assert.equal(nextParkingId([{ id: "1" }, { id: "3" }]), "2");
  assert.equal(nextParkingId([{ id: "A" }, { id: "1" }]), "2");
});

test("corner edit changes only the selected vertex", () => {
  assert.deepEqual(editCorner(rectangle, 0, [7, 8]), [[7, 8], [30, 10], [30, 30], [10, 30]]);
});

test("side resize moves its two adjacent vertices and preserves the opposite side", () => {
  assert.deepEqual(resizeSide(rectangle, 0, [20, 10], [20, 5], 100, 100), [[10, 5], [30, 5], [30, 30], [10, 30]]);
  assert.deepEqual(resizeSide(rectangle, 1, [30, 20], [25, 20], 100, 100), [[10, 10], [25, 10], [25, 30], [10, 30]]);
});

test("movement preserves shape offsets and constrains the full shape to image bounds", () => {
  assert.deepEqual(translateShape(rectangle, 5, 7, 100, 100), [[15, 17], [35, 17], [35, 37], [15, 37]]);
  assert.deepEqual(translateShape(rectangle, -20, 0, 100, 100), [[0, 10], [20, 10], [20, 30], [0, 30]]);
});

test("rotation preserves the center and returns to the same vertices after one turn", () => {
  const center = [20, 20];
  const quarter = rotatePoints(rectangle, center, Math.PI / 2);
  assert.deepEqual(quarter, [[30, 10], [30, 30], [10, 30], [10, 10]]);
  const full = rotatePoints(rectangle, center, Math.PI * 2);
  full.forEach((point, i) => point.forEach((value, axis) => close(value, rectangle[i][axis])));
});
