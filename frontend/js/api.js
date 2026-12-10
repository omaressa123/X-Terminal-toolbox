/** API client for the Image Processing Toolbox. */

const BASE = "";

export const api = {
  async listLabs() {
    const res = await fetch(`${BASE}/api/labs`);
    if (!res.ok) throw new Error("Failed to load labs");
    const data = await res.json();
    if (!data || typeof data.labs !== "object" || data.labs === null) {
      throw new Error("Invalid labs response");
    }
    return data.labs;
  },

  async uploadImage(file) {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${BASE}/api/upload`, {
      method: "POST",
      body: form,
    });
    if (!res.ok) {
      const text = await res.text().catch(() => "");
      throw new Error(text || `Upload failed (${res.status})`);
    }
    return res.json();
  },

  async processImage(imageId, labId, operationId, params = {}) {
    const form = new FormData();
    form.append("image_id", imageId);
    form.append("params", JSON.stringify(params));
    const res = await fetch(
      `${BASE}/api/process/${encodeURIComponent(labId)}/${encodeURIComponent(operationId)}`,
      {
        method: "POST",
        body: form,
      }
    );
    if (!res.ok) {
      const text = await res.text().catch(() => "");
      throw new Error(text || `Processing failed (${res.status})`);
    }
    const blob = await res.blob();
    const metadata = {};
    let resultImageId = null;
    for (const [key, value] of res.headers.entries()) {
      if (key.startsWith("x-")) metadata[key] = value;
      if (key.toLowerCase() === "x-image-id") resultImageId = value;
    }
    return { blob, metadata, url: URL.createObjectURL(blob), resultImageId };
  },

  async getImageInfo(imageId) {
    const res = await fetch(`${BASE}/api/image/${imageId}`);
    if (!res.ok) throw new Error("Failed to get image info");
    return res.json();
  },

  async compareImages(sourceImageId, resultImageId) {
    const form = new FormData();
    form.append("source_image_id", sourceImageId);
    form.append("result_image_id", resultImageId);
    const res = await fetch(`${BASE}/api/compare`, {
      method: "POST",
      body: form,
    });
    if (!res.ok) {
      const text = await res.text().catch(() => "");
      throw new Error(text || `Comparison failed (${res.status})`);
    }
    return res.json();
  },
};
