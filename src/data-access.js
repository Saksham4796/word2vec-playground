/** Browser-local, opt-in storage. No network requests or file uploads occur.
 * Callers validate the asset's scientific provenance before calling save().
 * A pinned SHA-256 may additionally restrict this cache to one exact asset.
 */
const DATABASE = "word2vec-playground-local-assets-v1";
const STORE = "verified-assets";
const HASH = /^[a-f0-9]{64}$/;

export async function sha256(buffer) {
  if (!globalThis.crypto?.subtle)
    throw new Error(
      "This browser cannot check the file. Open the playground in an up-to-date browser and try again.",
    );
  const digest = await globalThis.crypto.subtle.digest("SHA-256", buffer);
  return Array.from(new Uint8Array(digest), (byte) =>
    byte.toString(16).padStart(2, "0"),
  ).join("");
}

function openDatabase() {
  if (!globalThis.indexedDB)
    return Promise.reject(
      new Error(
        "Browser storage is unavailable. You can still open the local file each visit.",
      ),
    );
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE, 1);
    request.onupgradeneeded = () => {
      if (!request.result.objectStoreNames.contains(STORE))
        request.result.createObjectStore(STORE);
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () =>
      reject(request.error || new Error("Could not open browser storage."));
    request.onblocked = () =>
      reject(
        new Error(
          "Browser storage is blocked by another tab. Close the other playground tab and retry.",
        ),
      );
  });
}

async function transaction(mode, operation) {
  const database = await openDatabase();
  try {
    return await new Promise((resolve, reject) => {
      const tx = database.transaction(STORE, mode);
      const request = operation(tx.objectStore(STORE));
      let result;
      request.onsuccess = () => {
        result = request.result;
      };
      tx.oncomplete = () => resolve(result);
      tx.onerror = tx.onabort = () =>
        reject(
          tx.error ||
            request.error ||
            new Error(
              "The browser could not save this local file. Storage may be full or disabled.",
            ),
        );
    });
  } finally {
    database.close();
  }
}

/** All methods use only the current browser origin's IndexedDB storage.
 * save() is deliberately never invoked automatically: the UI must obtain opt-in.
 * read() checks stored bytes again; callers then re-run asset-specific validation.
 */
export function createLocalAssetCache(assetId, expectedSha256 = null) {
  if (!/^[a-z0-9-]{1,80}$/.test(assetId))
    throw new Error("Invalid local asset identifier.");
  if (expectedSha256 !== null && !HASH.test(expectedSha256))
    throw new Error("Invalid expected asset checksum.");
  const key = `${assetId}:${expectedSha256 || "verified-content"}`;
  return {
    get available() {
      return Boolean(globalThis.indexedDB && globalThis.crypto?.subtle);
    },
    async info() {
      const record = await transaction("readonly", (store) => store.get(key));
      return record
        ? {
            bytes: record.bytes,
            savedAt: record.savedAt,
            sha256: record.sha256,
          }
        : null;
    },
    async save(blob) {
      if (!(blob instanceof Blob) || !blob.size)
        throw new Error("The selected file is empty. Choose the file created by the preparation guide.");
      const digest = await sha256(await blob.arrayBuffer());
      if (expectedSha256 && digest !== expectedSha256)
        throw new Error(
          "This file does not match the original data. Follow the preparation guide and choose the file it creates. Nothing was saved.",
        );
      const record = {
        format: "word2vec-local-asset-v1",
        blob,
        bytes: blob.size,
        sha256: digest,
        savedAt: new Date().toISOString(),
      };
      await transaction("readwrite", (store) => store.put(record, key));
      return { bytes: record.bytes, savedAt: record.savedAt, sha256: digest };
    },
    async read() {
      const record = await transaction("readonly", (store) => store.get(key));
      if (!record) return null;
      if (
        record.format !== "word2vec-local-asset-v1" ||
        !(record.blob instanceof Blob) ||
        !HASH.test(record.sha256)
      )
        throw new Error(
          "The saved copy is unreadable. Remove it from this browser and select the file from your device again.",
        );
      const buffer = await record.blob.arrayBuffer();
      const digest = await sha256(buffer);
      if (
        digest !== record.sha256 ||
        (expectedSha256 && digest !== expectedSha256)
      )
        throw new Error(
          "The saved copy failed its integrity check. Remove it from this browser and select the file from your device again.",
        );
      return {
        buffer,
        bytes: record.bytes,
        savedAt: record.savedAt,
        sha256: digest,
      };
    },
    async remove() {
      await transaction("readwrite", (store) => store.delete(key));
    },
  };
}
