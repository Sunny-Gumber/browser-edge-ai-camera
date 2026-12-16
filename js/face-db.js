import { DB_KEY, POSE_SLOTS, POSE_SET, distanceToPercent } from './config.js';

let faceDB = [];

function persistSerializedDB(dbArray, onQuotaError) {
  try {
    const serializable = dbArray.map(person => ({
      id: person.id,
      name: person.name,
      samples: person.samples.map(s => ({
        pose: s.pose,
        score: s.score,
        descriptor: Array.from(s.descriptor),
        thumbnail: s.thumbnail
      }))
    }));
    localStorage.setItem(DB_KEY, JSON.stringify(serializable));
  } catch (err) {
    console.warn('localStorage quota exceeded:', err);
    if (onQuotaError) onQuotaError();
  }
}

export function loadDB() {
  try {
    const raw = localStorage.getItem(DB_KEY);
    if (!raw) {
      faceDB = [];
      return faceDB;
    }

    const parsed = JSON.parse(raw);
    let dirty = false;

    const cleaned = parsed.map(item => {
      let rawSamples = [];
      if (item.descriptor && !item.samples) {
        dirty = true;
        rawSamples = [{ pose: 'Front', score: 0.7, descriptor: item.descriptor, thumbnail: item.thumbnail }];
      } else {
        rawSamples = item.samples || [];
      }

      const byPose = new Map();
      for (const s of rawSamples) {
        if (!POSE_SET.has(s.pose)) {
          dirty = true;
          continue;
        }
        const score = typeof s.score === 'number' ? s.score : 0.7;
        if (!byPose.has(s.pose) || score > byPose.get(s.pose).score) {
          byPose.set(s.pose, {
            pose: s.pose,
            score,
            descriptor: new Float32Array(s.descriptor),
            thumbnail: s.thumbnail
          });
        } else {
          dirty = true;
        }
      }

      const ordered = POSE_SLOTS
        .filter(slot => byPose.has(slot))
        .map(slot => byPose.get(slot));

      const person = { id: item.id || String(Date.now()), name: item.name, samples: ordered, centroid: null };
      refreshCentroid(person);
      return person;
    }).filter(p => p.samples.length > 0);

    if (dirty) persistSerializedDB(cleaned);
    faceDB = cleaned;
    return faceDB;
  } catch (e) {
    console.error('Failed to load DB:', e);
    faceDB = [];
    return faceDB;
  }
}

export function getDB() {
  return faceDB;
}

export function saveDB(onQuotaError) {
  faceDB.forEach(person => {
    person.samples.sort((a, b) => POSE_SLOTS.indexOf(a.pose) - POSE_SLOTS.indexOf(b.pose));
    refreshCentroid(person);
  });
  persistSerializedDB(faceDB, onQuotaError);
}

export function removePersonById(id) {
  faceDB = faceDB.filter(item => item.id !== id);
  saveDB();
}

export function removePoseByPerson(personId, poseName) {
  const person = faceDB.find(p => p.id === personId);
  if (!person) return null;
  person.samples = person.samples.filter(s => s.pose !== poseName);
  if (person.samples.length === 0) {
    faceDB = faceDB.filter(p => p.id !== personId);
  }
  saveDB();
  return person;
}

export function clearAllDB() {
  faceDB = [];
  saveDB();
}

export function computeCentroid(samples) {
  const len = samples[0].descriptor.length;
  const avg = new Float32Array(len);
  for (const s of samples) {
    for (let i = 0; i < len; i++) avg[i] += s.descriptor[i];
  }
  for (let i = 0; i < len; i++) avg[i] /= samples.length;
  return avg;
}

export function refreshCentroid(person) {
  person.centroid = person.samples.length > 1 ? computeCentroid(person.samples) : null;
  return person.centroid;
}

export function evaluateAllAnglesForPerson(descriptor, person) {
  const perAngle = person.samples.map((sample, idx) => {
    const distance = window.faceapi.euclideanDistance(descriptor, sample.descriptor);
    return {
      idx,
      pose: sample.pose,
      thumbnail: sample.thumbnail,
      distance,
      similarity: distanceToPercent(distance)
    };
  });

  const bestAngle = perAngle.reduce((best, cur) => (cur.distance < best.distance ? cur : best), perAngle[0]);
  const centroid = person.samples.length > 1
    ? (person.centroid || refreshCentroid(person))
    : null;
  const centroidDist = centroid
    ? window.faceapi.euclideanDistance(descriptor, centroid)
    : null;

  const effectiveDist = centroidDist !== null ? Math.min(bestAngle.distance, centroidDist) : bestAngle.distance;

  return {
    person,
    distance: effectiveDist,
    similarity: distanceToPercent(effectiveDist),
    bestSampleIdx: bestAngle.idx,
    bestPose: bestAngle.pose,
    bestThumbnail: bestAngle.thumbnail,
    centroidDist,
    centroidSim: centroidDist !== null ? distanceToPercent(centroidDist) : null,
    perAngle
  };
}

export function matchAgainstDB(descriptor, threshold) {
  if (faceDB.length === 0) {
    return { matched: false, best: null, comparisons: [] };
  }

  const comparisons = faceDB
    .map(person => evaluateAllAnglesForPerson(descriptor, person))
    .sort((a, b) => a.distance - b.distance);

  const best = comparisons[0];
  const matched = best.distance <= threshold;
  return { matched, best, comparisons };
}

export function findConflictingPerson(descriptor, intendedName, threshold) {
  const duplicateGuardThreshold = Math.min(0.60, Math.max(threshold + 0.06, 0.56));
  const normalizedTarget = intendedName.trim().toLowerCase();

  let closestConflict = null;
  for (const person of faceDB) {
    if (person.name.trim().toLowerCase() === normalizedTarget) continue;
    const result = evaluateAllAnglesForPerson(descriptor, person);
    if (result.distance <= duplicateGuardThreshold) {
      if (!closestConflict || result.distance < closestConflict.distance) {
        closestConflict = result;
      }
    }
  }
  return closestConflict;
}