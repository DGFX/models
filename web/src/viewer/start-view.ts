import { type ArrayData, Splats } from "@sparkjsdev/radix";
import {
  MathUtils,
  Matrix4,
  type PerspectiveCamera,
  Spherical,
  Vector3,
} from "three/webgpu";

export type Viewpoint = "front" | "left" | "right" | "behind" | "above";

export type StartView = {
  target: Vector3;
  orbits: Record<Viewpoint, Spherical>;
};

type Samples = {
  count: number;
  centers: Float32Array;
  areas: Float32Array;
  sizes: Float32Array;
  usualSize: number;
};

type Surroundings = {
  covered: Float32Array;
  sharp: Float32Array;
  free: Float32Array;
};

type Direction = { x: number; y: number; z: number; solidAngle: number };

export const worldFromFile = new Matrix4().makeRotationX(Math.PI);

const FACE_SIDE = 8;
const FACE_BINS = FACE_SIDE * FACE_SIDE;
const SHELLS = 32;
const SHELL_OF_SCALE = 24;
const directions = Array.from({ length: 6 * FACE_BINS }, (_, bin) =>
  getDirection(bin),
);
const solidAngles = Float64Array.from(
  directions,
  ({ solidAngle }) => solidAngle,
);

export function getStartView(
  data: ArrayData,
  camera: PerspectiveCamera,
): StartView {
  const samples = readSamples(data);
  const getPoint = getPointsByShare(samples);

  const middle = getPoint(0.5);
  const isSeenFromOrigin =
    getPoint(0.98).z < 0 && Math.hypot(middle.x, middle.y) < -middle.z / 2;
  if (isSeenFromOrigin) {
    return getViewFrom(new Vector3(), new Vector3(0, 0, middle.z));
  }

  const low = getPoint(0.05);
  const high = getPoint(0.95);
  if (isPlace(samples)) return getViewInside(samples, low.distanceTo(high) / 8);

  const target = low.clone().add(high).divideScalar(2);
  const halfBox = high.clone().sub(low).divideScalar(2);
  const slope = Math.tan(MathUtils.degToRad(camera.fov / 2));
  const distance =
    halfBox.z + (1.2 * Math.max(halfBox.y, halfBox.x / camera.aspect)) / slope;
  return getViewFrom(target.clone().add(new Vector3(0, 0, distance)), target);
}

export function getViewFrom(position: Vector3, target: Vector3): StartView {
  const { radius, phi, theta } = new Spherical().setFromVector3(
    position.clone().sub(target),
  );
  return {
    target,
    orbits: {
      front: new Spherical(radius, phi, theta),
      left: new Spherical(radius, phi, theta - Math.PI / 2),
      right: new Spherical(radius, phi, theta + Math.PI / 2),
      behind: new Spherical(radius, phi, theta + Math.PI),
      above: new Spherical(radius, 0.15, theta),
    },
  };
}

function readSamples(data: ArrayData): Samples {
  const { bundle } = Splats.get(data);
  const count = Math.min(data.count, 60_000);
  const stride = data.count / count;
  const centers = new Float32Array(count * 3);
  const areas = new Float32Array(count);
  const sizes = new Float32Array(count);
  const decode = Splats.decoder(bundle);
  const splat = Splats.makeExtSplat();
  const center = new Vector3();
  for (let index = 0; index < count; index++) {
    const { scales, opacity } = decode(Math.floor(index * stride), splat);
    const xy = scales.x * scales.y;
    const yz = scales.y * scales.z;
    const zx = scales.z * scales.x;
    center.copy(splat.center).applyMatrix4(worldFromFile);
    center.toArray(centers, index * 3);
    areas[index] = Math.PI * opacity * (xy + yz + zx) * stride;
    sizes[index] = Math.sqrt(Math.max(xy, yz, zx));
  }
  const usualSize = sizes.slice().sort()[Math.floor(count / 2)] ?? 0;
  return { count, centers, areas, sizes, usualSize };
}

function getPointsByShare({ centers }: Samples) {
  const columns = [0, 1, 2].map((axis) =>
    centers.filter((_, index) => index % 3 === axis).sort(),
  );
  return (share: number) => {
    const [x, y, z] = columns.map(
      (column) => column[Math.floor((column.length - 1) * share)] ?? 0,
    );
    return new Vector3(x, y, z);
  };
}

function isPlace({ areas, sizes, usualSize }: Samples) {
  let area = 0;
  let farArea = 0;
  areas.forEach((splatArea, index) => {
    area += splatArea;
    if ((sizes[index] ?? 0) > 8 * usualSize) farArea += splatArea;
  });
  return farArea > area / 3;
}

function getViewInside(samples: Samples, scale: number): StartView {
  const rateTarget = (target: Vector3, step: number) => {
    const surroundings = lookAround(samples, target, scale, step);
    const sharpness = rateSharpness(surroundings, ({ y }) => y < 0.5);
    const rooms = [0, 1].map((turn) =>
      rateRoom(getOrbitsInside(surroundings.free, turn), scale),
    );
    return { target, rating: sharpness * Math.max(...rooms) };
  };
  const views = getTargets(samples, scale)
    .map((target) => rateTarget(target, 6))
    .sort((a, b) => b.rating - a.rating)
    .slice(0, 12)
    .map(({ target }) => rateTarget(target, 2))
    .sort((a, b) => b.rating - a.rating)
    .slice(0, 3)
    .flatMap(({ target }) => getViewsOf(target, samples, scale));
  return views.reduce((best, view) =>
    view.rating > best.rating ? view : best,
  );
}

function getTargets(
  { centers, sizes, usualSize }: Samples,
  scale: number,
): Vector3[] {
  const fine = Array.from(sizes.keys()).filter(
    (index) => (sizes[index] ?? 0) <= usualSize,
  );
  return Array.from({ length: 100 }, (_, step) => {
    const index = fine[Math.floor(((step * 0.618034) % 1) * fine.length)] ?? 0;
    const height = scale * 0.02 * 25 ** ((step * 0.754878) % 1);
    return new Vector3()
      .fromArray(centers, index * 3)
      .add(new Vector3(0, height, 0));
  });
}

function getViewsOf(target: Vector3, samples: Samples, scale: number) {
  const { free } = lookAround(samples, target, scale);
  const views = Array.from({ length: 8 }, (_, turn) => {
    const orbits = getOrbitsInside(free, turn);
    const position = new Vector3().setFromSpherical(orbits.front).add(target);
    const forward = target.clone().sub(position).normalize();
    const sharpness = rateSharpness(
      lookAround(samples, position, scale, 3),
      ({ x, y, z }) => x * forward.x + y * forward.y + z * forward.z > 0.88,
    );
    return { target, orbits, sharpness };
  });
  return views.map((view, turn) => {
    const [right, behind, left] = [2, 4, 6].map(
      (further) => views[(turn + further) % 8]?.sharpness ?? 0,
    );
    const sharpness =
      3 * view.sharpness + (right ?? 0) + (behind ?? 0) + (left ?? 0);
    return { ...view, rating: sharpness * rateRoom(view.orbits, scale) };
  });
}

function getOrbitsInside(free: Float32Array, turn: number) {
  const getOrbit = (phi: number, further = 0) => {
    const orbit = new Spherical(1, phi, ((turn + further) * Math.PI) / 4);
    const { x, y, z } = new Vector3().setFromSpherical(orbit);
    orbit.radius = 0.8 * (free[getBin(x, y, z)] ?? 0);
    return orbit;
  };
  const front = getOrbit(1.4);
  const raised = [0.15, 0.4, 0.65, 0.9, 1.15].map((phi) => getOrbit(phi));
  const above = raised.find(({ radius }) => radius > front.radius / 2);
  return {
    front,
    left: getOrbit(1.4, 6),
    right: getOrbit(1.4, 2),
    behind: getOrbit(1.4, 4),
    above: above ?? front,
  };
}

function rateRoom(
  { front, left, right, behind }: StartView["orbits"],
  scale: number,
) {
  const tightest = Math.min(
    front.radius,
    left.radius,
    right.radius,
    behind.radius,
  );
  return tightest / (tightest + scale / 4);
}

function rateSharpness(
  { covered, sharp }: Surroundings,
  isInView: (direction: Direction) => boolean,
) {
  let angle = 0;
  let coveredAngle = 0;
  let sharpAngle = 0;
  directions.forEach((direction, bin) => {
    if (!isInView(direction)) return;
    angle += direction.solidAngle;
    coveredAngle += direction.solidAngle * (covered[bin] ?? 0);
    sharpAngle += direction.solidAngle * (sharp[bin] ?? 0);
  });
  return (sharpAngle / angle) * (coveredAngle / angle) ** 2;
}

function lookAround(
  { count, centers, areas, sizes }: Samples,
  eye: Vector3,
  scale: number,
  step = 1,
): Surroundings {
  const layers = new Float32Array(directions.length * SHELLS);
  const sharpLayers = new Float32Array(directions.length * SHELLS);
  const shellUnits = 2 ** SHELL_OF_SCALE / (scale * scale);
  for (let index = 0; index < count; index += step) {
    const x = (centers[index * 3] ?? 0) - eye.x;
    const y = (centers[index * 3 + 1] ?? 0) - eye.y;
    const z = (centers[index * 3 + 2] ?? 0) - eye.z;
    const squared = x * x + y * y + z * z;
    if (squared === 0) continue;
    const units = Math.min(Math.max(squared * shellUnits, 1), 2 ** SHELLS - 1);
    const bin = getBin(x, y, z);
    const layer = bin * SHELLS + 31 - Math.clz32(units);
    const area = ((areas[index] ?? 0) * step) / (solidAngles[bin] ?? 1);
    const thickness = Math.min(area / squared, 50);
    const sharpDistance = (sizes[index] ?? 0) * 100;
    layers[layer] = (layers[layer] ?? 0) + thickness;
    sharpLayers[layer] =
      (sharpLayers[layer] ?? 0) +
      (thickness * squared) / (squared + sharpDistance * sharpDistance);
  }

  const covered = new Float32Array(directions.length);
  const sharp = new Float32Array(directions.length);
  const free = new Float32Array(directions.length).fill(scale);
  for (let bin = 0; bin < directions.length; bin++) {
    let light = 1;
    let sharpLight = 0;
    for (let shell = 0; shell < SHELLS; shell++) {
      const thickness = layers[bin * SHELLS + shell] ?? 0;
      if (thickness === 0) continue;
      const seen = light * (1 - Math.exp(-thickness));
      sharpLight +=
        (seen * (sharpLayers[bin * SHELLS + shell] ?? 0)) / thickness;
      if (light >= 0.5 && light - seen < 0.5) {
        free[bin] = scale * Math.min(2 ** ((shell - SHELL_OF_SCALE) / 2), 1);
      }
      light -= seen;
    }
    covered[bin] = 1 - light;
    sharp[bin] = sharpLight;
  }
  return { covered, sharp, free };
}

function getBin(x: number, y: number, z: number) {
  const ax = Math.abs(x);
  const ay = Math.abs(y);
  const az = Math.abs(z);
  let face = z < 0 ? 5 : 4;
  let reach = az;
  let u = x;
  let v = y;
  if (ax >= ay && ax >= az) {
    face = x < 0 ? 1 : 0;
    reach = ax;
    u = y;
    v = z;
  } else if (ay >= az) {
    face = y < 0 ? 3 : 2;
    reach = ay;
    v = z;
  }
  const half = FACE_SIDE / 2;
  const column = Math.min(Math.floor((u / reach + 1) * half), FACE_SIDE - 1);
  const row = Math.min(Math.floor((v / reach + 1) * half), FACE_SIDE - 1);
  return face * FACE_BINS + row * FACE_SIDE + column;
}

function getDirection(bin: number): Direction {
  const face = Math.floor(bin / FACE_BINS);
  const side = face % 2 ? -1 : 1;
  const half = FACE_SIDE / 2;
  const u = ((bin % FACE_SIDE) + 0.5) / half - 1;
  const v = (Math.floor((bin % FACE_BINS) / FACE_SIDE) + 0.5) / half - 1;
  const length = Math.hypot(1, u, v);
  const [x, y, z] = [
    [side, u, v] as const,
    [u, side, v] as const,
    [u, v, side] as const,
  ][Math.floor(face / 2)] ?? [0, 0, 0];
  return {
    x: x / length,
    y: y / length,
    z: z / length,
    solidAngle: 1 / (half * half * length ** 3),
  };
}
