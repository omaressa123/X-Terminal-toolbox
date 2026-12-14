/** API client for the Image Processing Toolbox. */

const BASE = "";

function errorMessage(text, fallback) {
  try {
    const data = JSON.parse(text);
    if (typeof data?.detail === "string" && data.detail) return data.detail;
  } catch {
    // Not JSON; fall through to the raw text.
  }
  return text || fallback;
}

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
      throw new Error(errorMessage(text, `Upload failed (${res.status})`));
    }
    return res.json();
  },

  async processImage(imageId, labId, operationId, params = {}, analysis = false) {
    const form = new FormData();
    form.append("image_id", imageId);
    form.append("params", JSON.stringify(params));
    const res = await fetch(
      `${BASE}/api/process/${encodeURIComponent(labId)}/${encodeURIComponent(operationId)}${analysis ? "?analysis=true" : ""}`,
      {
        method: "POST",
        body: form,
      }
    );
    if (!res.ok) {
      const text = await res.text().catch(() => "");
      throw new Error(errorMessage(text, `Processing failed (${res.status})`));
    }
    if (res.headers.get("content-type")?.includes("application/json")) {
      const payload = await res.json();
      const toBlob = (encoded, type) => {
        const binary = atob(encoded);
        const bytes = new Uint8Array(binary.length);
        for (let index = 0; index < binary.length; index += 1) {
          bytes[index] = binary.charCodeAt(index);
        }
        return new Blob([bytes], { type });
      };
      const blob = toBlob(payload.result.image_base64, payload.result.media_type);
      return {
        blob,
        metadata: {
          "x-metadata": JSON.stringify({
            operation: payload.operation,
            parameters: payload.parameters,
          }),
        },
        url: URL.createObjectURL(blob),
        resultImageId: payload.image_id,
        results: payload.results || {},
        visualizations: (payload.visualizations || []).map((item) => ({
          ...item,
          url: URL.createObjectURL(toBlob(item.image_base64, item.media_type)),
        })),
      };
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
      throw new Error(errorMessage(text, `Comparison failed (${res.status})`));
    }
    return res.json();
  },
};
