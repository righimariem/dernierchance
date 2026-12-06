import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowLeft,
  ArrowRight,
  CalendarClock,
  Eye,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";

import {
  clearPredictions,
  deletePrediction,
  getPrediction,
  getPredictions,
} from "../services/api";
import {
  Badge,
  EmptyState,
  ErrorPanel,
  SectionCard,
  Skeleton,
  Spinner,
} from "../components/ui";
import { FEATURE_LABELS } from "../lib/predictionOptions";
import { formatDateTime, formatNumber, formatPercent } from "../lib/format";

const PAGE_SIZE = 25;

function displayValue(key, value) {
  if (value === null || value === undefined || value === "") return "—";
  if (key === "previously_contacted") return Number(value) === 1 ? "Yes" : "No";
  return String(value);
}

export default function History() {
  const [searchInput, setSearchInput] = useState("");
  const [search, setSearch] = useState("");
  const [label, setLabel] = useState("");
  const [modelFilter, setModelFilter] = useState("");
  const [offset, setOffset] = useState(0);

  const [data, setData] = useState({ items: [], total: 0 });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [knownModels, setKnownModels] = useState([]);

  const [detail, setDetail] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);

  const [confirmId, setConfirmId] = useState(null);
  const [confirmClear, setConfirmClear] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const timer = setTimeout(() => {
      setSearch(searchInput.trim());
      setOffset(0);
    }, 350);
    return () => clearTimeout(timer);
  }, [searchInput]);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const params = { limit: PAGE_SIZE, offset };
      if (label) params.label = label;
      if (modelFilter) params.model = modelFilter;
      if (search) params.search = search;
      const result = await getPredictions(params);
      setData(result);
      setError(null);
      setKnownModels((previous) =>
        Array.from(new Set([...previous, ...result.items.map((item) => item.model_name)])),
      );
    } catch (requestError) {
      setError(requestError);
    } finally {
      setLoading(false);
    }
  }, [offset, label, modelFilter, search]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    if (!detail) return undefined;
    const onKey = (event) => {
      if (event.key === "Escape") setDetail(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [detail]);

  const openDetail = async (id) => {
    setDetail({ id, loading: true });
    setDetailLoading(true);
    try {
      const record = await getPrediction(id);
      setDetail(record);
    } catch (requestError) {
      setDetail(null);
      setError(requestError);
    } finally {
      setDetailLoading(false);
    }
  };

  const handleDelete = async (id) => {
    setDeletingId(id);
    try {
      await deletePrediction(id);
      setConfirmId(null);
      if (data.items.length === 1 && offset > 0) {
        setOffset(Math.max(0, offset - PAGE_SIZE));
      } else {
        await load();
      }
    } catch (requestError) {
      setError(requestError);
    } finally {
      setDeletingId(null);
    }
  };

  const handleClearAll = async () => {
    setBusy(true);
    try {
      await clearPredictions();
      setConfirmClear(false);
      setOffset(0);
      setKnownModels([]);
      await load();
    } catch (requestError) {
      setError(requestError);
    } finally {
      setBusy(false);
    }
  };

  const filtersActive = Boolean(search || label || modelFilter);
  const firstItem = data.total === 0 ? 0 : offset + 1;
  const lastItem = Math.min(offset + PAGE_SIZE, data.total);

  return (
    <div className="space-y-5">
      <SectionCard
        title="Stored predictions"
        subtitle={`${formatNumber(data.total)} real model predictions saved by the API`}
        action={
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => load()}
              className="btn-ghost px-3! py-2!"
              aria-label="Refresh history"
            >
              <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
            </button>
            {confirmClear ? (
              <div className="flex items-center gap-2 rounded-xl border border-red-200 bg-red-50 px-2.5 py-1.5">
                <span className="text-xs font-medium text-red-700">Delete all records?</span>
                <button
                  type="button"
                  onClick={handleClearAll}
                  disabled={busy}
                  className="rounded-lg bg-red-600 px-2 py-1 text-xs font-semibold text-white hover:bg-red-700 disabled:opacity-60"
                >
                  {busy ? "Clearing…" : "Yes, clear"}
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmClear(false)}
                  className="text-xs font-semibold text-red-700 hover:underline"
                >
                  Cancel
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setConfirmClear(true)}
                disabled={data.total === 0}
                className="btn-ghost px-3! py-2! text-red-600! hover:bg-red-50! disabled:text-ink-500!"
              >
                <Trash2 size={14} /> Clear history
              </button>
            )}
          </div>
        }
      >
        <div className="mb-4 grid gap-2.5 sm:grid-cols-[minmax(0,1fr)_150px_180px]">
          <div className="relative">
            <Search
              size={15}
              className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-ink-500"
            />
            <input
              value={searchInput}
              onChange={(event) => setSearchInput(event.target.value)}
              placeholder="Search model, result or customer data…"
              className="field-input pl-9!"
            />
          </div>
          <select
            value={label}
            onChange={(event) => {
              setLabel(event.target.value);
              setOffset(0);
            }}
            className="field-input"
          >
            <option value="">All results</option>
            <option value="yes">Subscribed (yes)</option>
            <option value="no">Not subscribed (no)</option>
          </select>
          <select
            value={modelFilter}
            onChange={(event) => {
              setModelFilter(event.target.value);
              setOffset(0);
            }}
            className="field-input"
          >
            <option value="">All models</option>
            {knownModels.map((model) => (
              <option key={model} value={model}>
                {model}
              </option>
            ))}
          </select>
        </div>

        {error ? (
          <ErrorPanel error={error} onRetry={load} title="Could not load the prediction history" />
        ) : loading ? (
          <div className="space-y-2">
            {[0, 1, 2, 3, 4].map((index) => (
              <Skeleton key={index} className="h-12 w-full" />
            ))}
          </div>
        ) : data.items.length === 0 ? (
          <EmptyState
            icon={CalendarClock}
            title={filtersActive ? "No prediction matches these filters" : "No predictions yet"}
            description={
              filtersActive
                ? "Try clearing the search or the filters."
                : "Successful predictions are stored automatically. Score a customer to see the first record here."
            }
            action={
              filtersActive ? (
                <button
                  type="button"
                  onClick={() => {
                    setSearchInput("");
                    setLabel("");
                    setModelFilter("");
                    setOffset(0);
                  }}
                  className="btn-ghost"
                >
                  Clear filters
                </button>
              ) : (
                <Link to="/predict" className="btn-accent">
                  <Sparkles size={15} /> Make a prediction
                </Link>
              )
            }
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[760px] text-left text-sm">
              <thead>
                <tr className="border-b border-mist-200 text-[11px] uppercase tracking-[0.08em] text-ink-500">
                  <th className="py-2.5 pr-3 font-semibold">ID</th>
                  <th className="px-3 py-2.5 font-semibold">Date &amp; time</th>
                  <th className="px-3 py-2.5 font-semibold">Result</th>
                  <th className="px-3 py-2.5 font-semibold">Model</th>
                  <th className="px-3 py-2.5 text-right font-semibold">Probability</th>
                  <th className="py-2.5 pl-3 text-right font-semibold">Actions</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((item) => (
                  <tr
                    key={item.id}
                    className="border-b border-mist-100 transition last:border-0 hover:bg-mist-50/70"
                  >
                    <td className="py-3 pr-3 font-mono text-xs text-ink-500">#{item.id}</td>
                    <td className="whitespace-nowrap px-3 py-3 text-navy-800">
                      {formatDateTime(item.created_at)}
                    </td>
                    <td className="px-3 py-3">
                      <Badge tone={item.predicted_label === "yes" ? "success" : "navy"}>
                        {item.predicted_label.toUpperCase()}
                      </Badge>
                    </td>
                    <td className="px-3 py-3 font-medium text-navy-800">{item.model_name}</td>
                    <td className="px-3 py-3 text-right tabular-nums text-navy-800">
                      {item.probability !== null && item.probability !== undefined
                        ? formatPercent(item.probability, 1)
                        : "—"}
                    </td>
                    <td className="py-3 pl-3">
                      <div className="flex items-center justify-end gap-1.5">
                        {confirmId === item.id ? (
                          <>
                            <button
                              type="button"
                              onClick={() => handleDelete(item.id)}
                              disabled={deletingId === item.id}
                              className="rounded-lg bg-red-600 px-2 py-1 text-xs font-semibold text-white hover:bg-red-700 disabled:opacity-60"
                            >
                              {deletingId === item.id ? "…" : "Delete"}
                            </button>
                            <button
                              type="button"
                              onClick={() => setConfirmId(null)}
                              className="rounded-lg border border-mist-200 px-2 py-1 text-xs font-semibold text-ink-500 hover:bg-mist-50"
                            >
                              Keep
                            </button>
                          </>
                        ) : (
                          <>
                            <button
                              type="button"
                              onClick={() => openDetail(item.id)}
                              className="rounded-lg border border-mist-200 p-1.5 text-ink-500 transition hover:border-aqua-400 hover:text-aqua-700"
                              aria-label={`View prediction ${item.id}`}
                            >
                              <Eye size={14} />
                            </button>
                            <button
                              type="button"
                              onClick={() => setConfirmId(item.id)}
                              className="rounded-lg border border-mist-200 p-1.5 text-ink-500 transition hover:border-red-300 hover:text-red-600"
                              aria-label={`Delete prediction ${item.id}`}
                            >
                              <Trash2 size={14} />
                            </button>
                          </>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-mist-100 pt-4">
          <p className="text-xs text-ink-500">
            Showing {formatNumber(firstItem)}–{formatNumber(lastItem)} of {formatNumber(data.total)}
          </p>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
              disabled={offset === 0 || loading}
              className="btn-ghost px-3! py-2!"
            >
              <ArrowLeft size={14} /> Previous
            </button>
            <button
              type="button"
              onClick={() => setOffset(offset + PAGE_SIZE)}
              disabled={offset + PAGE_SIZE >= data.total || loading}
              className="btn-ghost px-3! py-2!"
            >
              Next <ArrowRight size={14} />
            </button>
          </div>
        </div>
      </SectionCard>

      {detail ? (
        <div className="fixed inset-0 z-50 flex items-end justify-center bg-navy-950/50 p-0 backdrop-blur-sm sm:items-center sm:p-6">
          <button
            type="button"
            aria-label="Close details"
            onClick={() => setDetail(null)}
            className="absolute inset-0"
          />
          <div className="relative z-10 max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-t-2xl bg-white shadow-2xl sm:rounded-2xl">
            <div className="sticky top-0 flex items-start justify-between gap-3 border-b border-mist-200 bg-white px-5 py-4">
              <div>
                <h3 className="text-sm font-semibold text-navy-900">
                  Prediction #{detail.id}
                </h3>
                <p className="mt-0.5 text-xs text-ink-500">
                  {formatDateTime(detail.created_at)} · {detail.model_name}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setDetail(null)}
                className="rounded-lg border border-mist-200 p-1.5 text-ink-500 hover:bg-mist-50"
                aria-label="Close"
              >
                <X size={16} />
              </button>
            </div>

            <div className="px-5 py-5">
              {detailLoading ? (
                <div className="flex items-center justify-center gap-2 py-10 text-sm text-ink-500">
                  <Spinner /> Loading record…
                </div>
              ) : (
                <>
                  <div className="mb-4 flex flex-wrap items-center gap-2">
                    <Badge tone={detail.predicted_label === "yes" ? "success" : "navy"}>
                      {detail.predicted_label.toUpperCase()}
                    </Badge>
                    <span className="text-xs text-ink-500">
                      class {detail.prediction} ·{" "}
                      {detail.probability !== null && detail.probability !== undefined
                        ? `${formatPercent(detail.probability, 2)} probability`
                        : "no probability for this estimator"}
                    </span>
                  </div>
                  <p className="mb-2 text-[10px] font-semibold uppercase tracking-[0.14em] text-ink-500">
                    Customer input sent to the model
                  </p>
                  <dl className="grid gap-x-5 gap-y-0 sm:grid-cols-2">
                    {Object.entries(detail.input).map(([key, value]) => (
                      <div
                        key={key}
                        className="flex items-baseline justify-between gap-3 border-b border-dashed border-mist-200 py-2"
                      >
                        <dt className="text-xs text-ink-500">{FEATURE_LABELS[key] || key}</dt>
                        <dd className="text-right text-xs font-semibold text-navy-900">
                          {displayValue(key, value)}
                        </dd>
                      </div>
                    ))}
                  </dl>
                </>
              )}
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
