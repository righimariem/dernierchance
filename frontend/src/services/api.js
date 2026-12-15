import axios from "axios";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api";

const client = axios.create({
  baseURL: API_BASE_URL,
  timeout: 20000,
  headers: { "Content-Type": "application/json" },
});

export class ApiError extends Error {
  constructor(message, { status = 0, code = null, unavailable = false } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.unavailable = unavailable;
  }
}

function formatValidationDetail(detail) {
  return detail
    .map((item) => {
      const location = (item.loc || []).filter((part) => part !== "body").join(".");
      return location ? `${location}: ${item.msg}` : item.msg;
    })
    .join(" · ");
}

client.interceptors.response.use(
  (response) => response,
  (error) => {
    if (axios.isCancel(error)) {
      return Promise.reject(error);
    }

    if (!error.response) {
      const timedOut = error.code === "ECONNABORTED";
      return Promise.reject(
        new ApiError(
          timedOut
            ? "The BankPredict API did not answer in time. Please try again."
            : "Cannot reach the BankPredict API. Start the backend (uvicorn main:app --reload) and check VITE_API_BASE_URL.",
          { unavailable: true },
        ),
      );
    }

    const { status, data } = error.response;
    const detail = data?.detail;
    let message = typeof detail === "object" && detail !== null ? detail.message : null;
    let code = typeof detail === "object" && detail !== null ? detail.code ?? null : null;

    if (Array.isArray(detail)) {
      message = formatValidationDetail(detail);
      code = "validation_error";
    } else if (!message && typeof detail === "string") {
      message = detail;
    }

    if (!message) {
      message = `Request failed with status ${status}.`;
    }

    return Promise.reject(new ApiError(message, { status, code }));
  },
);

export const getHealth = () => client.get("/health").then((response) => response.data);

export const getModels = () =>
  client.get("/models").then((response) => response.data);

export const getModelInfo = (model) =>
  client
    .get("/model-info", { params: model ? { model } : {} })
    .then((response) => response.data);

export const getAnalyticsOverview = (params = {}) =>
  client.get("/analytics/overview", { params }).then((response) => response.data);

export const getModelPerformance = () =>
  client.get("/model-performance").then((response) => response.data);

export const predictSubscription = (payload, model) =>
  client
    .post("/predict", model ? { ...payload, model } : payload)
    .then((response) => response.data);

export const getPredictions = (params = {}) =>
  client.get("/predictions", { params }).then((response) => response.data);

export const getPrediction = (id) =>
  client.get(`/predictions/${id}`).then((response) => response.data);

export const deletePrediction = (id) =>
  client.delete(`/predictions/${id}`).then((response) => response.data);

export const clearPredictions = () =>
  client.delete("/predictions").then((response) => response.data);
