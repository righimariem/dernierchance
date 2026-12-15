import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Gauge,
  History as HistoryIcon,
  Info,
  Phone,
  RotateCcw,
  Sparkles,
  TrendingUp,
  UserRound,
  XCircle,
} from "lucide-react";

import { getModelInfo, getModels, predictSubscription } from "../services/api";
import useApiQuery from "../hooks/useApiQuery";
import { Badge, ErrorPanel, SectionCard, Spinner } from "../components/ui";
import { formatPercent } from "../lib/format";
import {
  CONTACT_OPTIONS,
  DAY_OPTIONS,
  ECONOMIC_FIELDS,
  EDUCATION_OPTIONS,
  FORM_DEFAULTS,
  JOB_OPTIONS,
  MARITAL_OPTIONS,
  MONTH_OPTIONS,
  POUTCOME_OPTIONS,
  TRISTATE_OPTIONS,
  buildPredictionPayload,
  validatePredictionForm,
} from "../lib/predictionOptions";

function Field({ label, error, hint, className = "", children }) {
  return (
    <div className={className}>
      <label className="field-label">{label}</label>
      {children}
      {error ? (
        <p className="mt-1 text-xs font-medium text-red-600">{error}</p>
      ) : hint ? (
        <p className="mt-1 text-xs text-ink-500">{hint}</p>
      ) : null}
    </div>
  );
}

function SelectInput({ value, onChange, options }) {
  return (
    <select value={value} onChange={onChange} className="field-input">
      {options.map((option) => (
        <option key={option.value} value={option.value}>
          {option.label}
        </option>
      ))}
    </select>
  );
}

function TextInput({ value, onChange, type = "text", placeholder, min, max, step, disabled }) {
  return (
    <input
      type={type}
      value={value}
      onChange={onChange}
      placeholder={placeholder}
      min={min}
      max={max}
      step={step}
      disabled={disabled}
      className="field-input"
    />
  );
}

function FormSection({ icon: Icon, step, title, description, children }) {
  return (
    <section className="card overflow-hidden">
      <header className="flex items-start gap-3 border-b border-mist-100 bg-mist-50/60 px-5 py-4">
        <span className="grid size-9 shrink-0 place-items-center rounded-xl bg-navy-900 text-aqua-400">
          <Icon size={16} />
        </span>
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-ink-500">
            Step {step}
          </p>
          <h2 className="text-sm font-semibold text-navy-900">{title}</h2>
          <p className="mt-0.5 text-xs text-ink-500">{description}</p>
        </div>
      </header>
      <div className="grid gap-4 px-5 py-5 sm:grid-cols-2">{children}</div>
    </section>
  );
}

export default function Predict() {
  const catalogFetcher = useCallback(() => getModels(), []);
  const { data: catalog, error: catalogError } = useApiQuery(catalogFetcher);

  const [modelKey, setModelKey] = useState("");
  useEffect(() => {
    if (catalog?.default && !modelKey) setModelKey(catalog.default);
  }, [catalog, modelKey]);

  const infoFetcher = useCallback(
    () => (modelKey ? getModelInfo(modelKey) : Promise.resolve(null)),
    [modelKey],
  );
  const {
    data: info,
    loading: infoLoading,
    error: infoError,
    reload: reloadInfo,
  } = useApiQuery(infoFetcher, { immediate: false });

  useEffect(() => {
    if (modelKey) reloadInfo();
  }, [modelKey, reloadInfo]);

  const [values, setValues] = useState(FORM_DEFAULTS);
  const [errors, setErrors] = useState({});
  const [result, setResult] = useState(null);
  const [submitError, setSubmitError] = useState(null);
  const [pending, setPending] = useState(false);
  const resultRef = useRef(null);

  const selectedModel = catalog?.models?.find((entry) => entry.key === modelKey) || null;
  const modelLoaded = Boolean(info?.model_loaded && info?.preprocessor_loaded);

  const updateField = (name) => (event) => {
    const { value } = event.target;
    setValues((previous) => ({ ...previous, [name]: value }));
    setErrors((previous) => {
      if (!previous[name]) return previous;
      const next = { ...previous };
      delete next[name];
      return next;
    });
  };

  const setContacted = (flag) => {
    setValues((previous) => ({
      ...previous,
      previously_contacted: flag,
      pdays: flag === 0 ? "" : previous.pdays,
    }));
    setErrors((previous) => {
      if (!previous.pdays) return previous;
      const next = { ...previous };
      delete next.pdays;
      return next;
    });
  };

  const handleReset = () => {
    setValues(FORM_DEFAULTS);
    setErrors({});
    setResult(null);
    setSubmitError(null);
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    const validation = validatePredictionForm(values);
    setErrors(validation);
    if (Object.keys(validation).length > 0) {
      setSubmitError(null);
      document.getElementById("prediction-form")?.scrollIntoView({ behavior: "smooth", block: "start" });
      return;
    }

    setPending(true);
    setSubmitError(null);
    setResult(null);
    try {
      const prediction = await predictSubscription(buildPredictionPayload(values), modelKey);
      setResult(prediction);
      requestAnimationFrame(() => {
        resultRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
    } catch (requestError) {
      setSubmitError(requestError);
    } finally {
      setPending(false);
    }
  };

  const isYes = result?.predicted_label === "yes";

  return (
    <div className="space-y-5">
      {infoError ? (
        <ErrorPanel error={infoError} title="Could not read the model status" />
      ) : null}

      {!infoLoading && info && !modelLoaded ? (
        <div className="card border-amber-200 bg-amber-50/80 p-5 animate-fade-up">
          <div className="flex items-start gap-3">
            <span className="grid size-10 shrink-0 place-items-center rounded-xl bg-amber-100 text-amber-700">
              <AlertTriangle size={18} />
            </span>
            <div className="min-w-0">
              <p className="text-sm font-semibold text-amber-900">Model inference is not ready</p>
              <p className="mt-1 text-sm text-amber-800">
                {info?.model_loaded
                  ? "The preprocessing artifact is missing, so the API cannot score customers."
                  : "The trained classifier is not loaded, so prediction is disabled. Prediction is never simulated."}
              </p>
              <p className="mt-2 rounded-lg bg-white/70 px-3 py-2 font-mono text-[11px] break-all text-amber-900">
                {info.model_loaded ? info.preprocessor_path : info.model_path}
              </p>
              <p className="mt-2 text-xs text-amber-800">
                Save the tuned model there (or set <code>BANK_MODEL_PATH</code>) and restart the API.
                The preprocessor, dataset analytics and evaluation pages already work.
              </p>
            </div>
          </div>
        </div>
      ) : null}

      {catalogError ? (
        <ErrorPanel error={catalogError} title="Could not read the model list" />
      ) : null}

      <SectionCard
        title="Model"
        subtitle="Choose the classifier that scores this customer"
        action={<Badge tone="navy">{catalog?.models?.length ?? 4} models</Badge>}
      >
        <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-4">
          {(catalog?.models ?? []).map((entry) => {
            const active = entry.key === modelKey;
            return (
              <button
                key={entry.key}
                type="button"
                onClick={() => setModelKey(entry.key)}
                className={`rounded-xl border px-3 py-3 text-left transition ${
                  active
                    ? "border-aqua-500 bg-aqua-500/10"
                    : "border-mist-200 bg-white hover:border-mist-300"
                }`}
              >
                <span className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-navy-900">{entry.label}</span>
                  <span
                    className={`size-2 shrink-0 rounded-full ${
                      entry.loaded ? "bg-aqua-500" : "bg-amber-400"
                    }`}
                  />
                </span>
                <span className="mt-1 block text-[11px] text-ink-500">
                  {entry.kind === "oneclass" ? "Trained on NO only" : "Trained on NO and YES"}
                </span>
              </button>
            );
          })}
        </div>
        <p className="mt-3 text-xs leading-relaxed text-ink-500">
          {selectedModel?.kind === "oneclass"
            ? "The One-Class SVM learns the NO profile only. A customer outside that profile is flagged YES."
            : "This supervised model learns from both classes. The API returns its probability when the estimator provides one."}
        </p>
      </SectionCard>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.55fr)_minmax(0,1fr)]">
        <form id="prediction-form" onSubmit={handleSubmit} className="space-y-5">
          <FormSection
            icon={UserRound}
            step={1}
            title="Personal information"
            description="Profile and financial situation of the customer"
          >
            <Field label="Age" error={errors.age}>
              <TextInput
                type="number"
                min={17}
                max={100}
                value={values.age}
                onChange={updateField("age")}
              />
            </Field>
            <Field label="Job">
              <SelectInput value={values.job} onChange={updateField("job")} options={JOB_OPTIONS} />
            </Field>
            <Field label="Marital status">
              <SelectInput
                value={values.marital}
                onChange={updateField("marital")}
                options={MARITAL_OPTIONS}
              />
            </Field>
            <Field label="Education">
              <SelectInput
                value={values.education}
                onChange={updateField("education")}
                options={EDUCATION_OPTIONS}
              />
            </Field>
            <Field label="Credit in default">
              <SelectInput
                value={values.default}
                onChange={updateField("default")}
                options={TRISTATE_OPTIONS}
              />
            </Field>
            <Field label="Housing loan">
              <SelectInput
                value={values.housing}
                onChange={updateField("housing")}
                options={TRISTATE_OPTIONS}
              />
            </Field>
            <Field label="Personal loan">
              <SelectInput
                value={values.loan}
                onChange={updateField("loan")}
                options={TRISTATE_OPTIONS}
              />
            </Field>
          </FormSection>

          <FormSection
            icon={Phone}
            step={2}
            title="Contact information"
            description="Channel and timing of the last contact"
          >
            <Field label="Contact type">
              <SelectInput
                value={values.contact}
                onChange={updateField("contact")}
                options={CONTACT_OPTIONS}
              />
            </Field>
            <Field label="Contact month">
              <SelectInput value={values.month} onChange={updateField("month")} options={MONTH_OPTIONS} />
            </Field>
            <Field label="Contact day of week" className="sm:col-span-2">
              <SelectInput
                value={values.day_of_week}
                onChange={updateField("day_of_week")}
                options={DAY_OPTIONS}
              />
            </Field>
          </FormSection>

          <FormSection
            icon={HistoryIcon}
            step={3}
            title="Previous campaign information"
            description="Behaviour observed during earlier campaigns"
          >
            <Field
              label="Previously contacted"
              hint="pdays is only required when the customer was contacted before"
              className="sm:col-span-2"
            >
              <div className="grid grid-cols-2 gap-2">
                {[
                  { flag: 0, label: "No — first contact" },
                  { flag: 1, label: "Yes — contacted before" },
                ].map((option) => {
                  const active = values.previously_contacted === option.flag;
                  return (
                    <button
                      key={option.flag}
                      type="button"
                      onClick={() => setContacted(option.flag)}
                      className={`rounded-xl border px-3 py-2.5 text-sm font-semibold transition ${
                        active
                          ? "border-aqua-500 bg-aqua-500/10 text-aqua-700"
                          : "border-mist-200 bg-white text-ink-500 hover:border-mist-300"
                      }`}
                    >
                      {option.label}
                    </button>
                  );
                })}
              </div>
            </Field>
            <Field
              label="Days since previous contact (pdays)"
              error={errors.pdays}
              hint={values.previously_contacted === 0 ? "Sent as null (never contacted)" : "0 – 998 days"}
            >
              <TextInput
                type="number"
                min={0}
                max={998}
                value={values.pdays}
                onChange={updateField("pdays")}
                disabled={values.previously_contacted === 0}
                placeholder={values.previously_contacted === 0 ? "Not applicable" : "e.g. 6"}
              />
            </Field>
            <Field label="Previous contacts (previous)" error={errors.previous}>
              <TextInput
                type="number"
                min={0}
                max={50}
                value={values.previous}
                onChange={updateField("previous")}
              />
            </Field>
            <Field label="Previous campaign outcome" className="sm:col-span-2">
              <SelectInput
                value={values.poutcome}
                onChange={updateField("poutcome")}
                options={POUTCOME_OPTIONS}
              />
            </Field>
          </FormSection>

          <FormSection
            icon={TrendingUp}
            step={4}
            title="Economic indicators"
            description="Macroeconomic context at the time of the call"
          >
            {ECONOMIC_FIELDS.map((field) => (
              <Field
                key={field.name}
                label={field.label}
                error={errors[field.name]}
                hint={`${field.hint} · range ${field.min} – ${field.max}`}
              >
                <TextInput
                  type="number"
                  step={field.step}
                  min={field.min}
                  max={field.max}
                  value={values[field.name]}
                  onChange={updateField(field.name)}
                />
              </Field>
            ))}
          </FormSection>

          <div className="card flex flex-wrap items-center justify-between gap-3 p-4">
            <p className="flex items-center gap-2 text-xs text-ink-500">
              <Info size={14} />
              duration and campaign are excluded — they are not known before the call.
            </p>
            <div className="flex items-center gap-2">
              <button type="button" onClick={handleReset} className="btn-ghost">
                <RotateCcw size={15} /> Reset
              </button>
              <button type="submit" disabled={pending || !modelLoaded} className="btn-accent">
                {pending ? <Spinner size={16} /> : <Sparkles size={15} />}
                {pending ? "Scoring…" : "Predict subscription"}
                {!pending ? <ArrowRight size={15} /> : null}
              </button>
            </div>
          </div>
          {!modelLoaded && !infoLoading ? (
            <p className="-mt-2 text-right text-xs text-ink-500">
              Prediction is disabled until the backend loads a trained classifier.
            </p>
          ) : null}
        </form>

        <div className="space-y-5 lg:sticky lg:top-24 lg:self-start" ref={resultRef}>
          <div className="card overflow-hidden animate-fade-up">
            <div className="border-b border-mist-100 px-5 py-4">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-navy-900">
                <Gauge size={15} className="text-aqua-600" /> Prediction result
              </h2>
              <p className="mt-0.5 text-xs text-ink-500">
                Returned by the API — never simulated in the browser
              </p>
            </div>

            <div className="p-5">
              {pending ? (
                <div className="flex flex-col items-center justify-center gap-3 py-14 text-center">
                  <Spinner size={26} className="text-aqua-600" />
                  <p className="text-sm font-medium text-navy-900">Running the saved pipeline…</p>
                  <p className="text-xs text-ink-500">Preprocessing → classifier → result</p>
                </div>
              ) : submitError ? (
                <ErrorPanel error={submitError} title="Prediction failed" />
              ) : result ? (
                <div className="animate-fade-up space-y-4">
                  <div
                    className={`relative overflow-hidden rounded-2xl p-6 ${
                      isYes
                        ? "bg-gradient-to-br from-aqua-300 via-aqua-400 to-aqua-500 text-navy-950"
                        : "bg-gradient-to-br from-navy-950 via-navy-900 to-navy-700 text-white"
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      {isYes ? <CheckCircle2 size={18} /> : <XCircle size={18} />}
                      <span className="text-[11px] font-semibold uppercase tracking-[0.16em]">
                        {isYes ? "Predicted subscriber" : "Predicted non-subscriber"}
                      </span>
                    </div>
                    <p className="mt-3 text-5xl font-extrabold tracking-tight">
                      {result.predicted_label.toUpperCase()}
                    </p>
                    <p className={`mt-1 text-sm ${isYes ? "text-navy-900/80" : "text-white/70"}`}>
                      {isYes
                        ? "The model expects this customer to subscribe to the term deposit."
                        : "The model does not expect this customer to subscribe."}
                    </p>
                    <span
                      className={`pointer-events-none absolute -right-8 -top-8 size-28 rounded-full ${
                        isYes ? "bg-white/20" : "bg-aqua-400/15"
                      }`}
                    />
                  </div>

                  <div className="space-y-2.5 rounded-xl border border-mist-200 p-4">
                    <div className="flex items-center justify-between text-sm">
                      <span className="text-ink-500">Model</span>
                      <span className="font-semibold text-navy-900">{result.model_name}</span>
                    </div>
                    <div className="flex items-center justify-between text-sm">
                      <span className="text-ink-500">Class</span>
                      <span className="font-semibold text-navy-900">
                        {result.prediction} · {result.predicted_label}
                      </span>
                    </div>
                    <div className="flex items-start justify-between gap-3 text-sm">
                      <span className="text-ink-500">Probability</span>
                      {result.probability !== null && result.probability !== undefined ? (
                        <span className="font-semibold text-navy-900">
                          {formatPercent(result.probability, 1)}
                        </span>
                      ) : (
                        <span className="max-w-[190px] text-right text-xs text-ink-500">
                          Not available — this estimator exposes no predict_proba
                        </span>
                      )}
                    </div>
                    {result.probability !== null && result.probability !== undefined ? (
                      <div className="h-1.5 overflow-hidden rounded-full bg-mist-100">
                        <div
                          className="h-full rounded-full bg-aqua-500 transition-all duration-700"
                          style={{ width: `${Math.min(100, result.probability * 100)}%` }}
                        />
                      </div>
                    ) : null}
                    {result.decision_score !== null && result.decision_score !== undefined ? (
                      <div className="flex items-center justify-between text-sm">
                        <span className="text-ink-500">Decision score</span>
                        <span className="font-semibold text-navy-900">
                          {result.decision_score.toFixed(3)}
                        </span>
                      </div>
                    ) : null}
                    <p className="flex items-center gap-1.5 border-t border-dashed border-mist-200 pt-2.5 text-[11px] text-ink-500">
                      <CheckCircle2 size={12} className="text-aqua-600" /> Saved to the prediction history
                    </p>
                  </div>
                </div>
              ) : (
                <div className="flex flex-col items-center justify-center py-12 text-center">
                  <span className="grid size-14 place-items-center rounded-2xl bg-mist-100 text-ink-500">
                    <Sparkles size={22} />
                  </span>
                  <p className="mt-4 text-sm font-semibold text-navy-900">Ready to score</p>
                  <p className="mt-1 max-w-[240px] text-xs text-ink-500">
                    Complete the 19 features and submit to receive a real prediction from the
                    trained classifier.
                  </p>
                </div>
              )}
            </div>
          </div>

          <div className="card p-5">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-navy-900">Model information</h3>
              <Badge tone={modelLoaded ? "success" : "warning"}>
                {infoLoading ? "checking" : modelLoaded ? "loaded" : "not loaded"}
              </Badge>
            </div>
            <dl className="mt-4 space-y-2.5 text-xs">
              {[
                ["Model", info?.model_name ?? "—"],
                ["Version", info?.model_version ?? "Not specified"],
                ["Features", info ? `${info.feature_count} inputs` : "—"],
                [
                  "Probability",
                  info?.probability_supported ? info.probability_method : "Not available",
                ],
                ["Evaluation", info?.evaluation_status ?? "—"],
              ].map(([key, value]) => (
                <div key={key} className="flex items-center justify-between gap-3">
                  <dt className="text-ink-500">{key}</dt>
                  <dd className="text-right font-semibold text-navy-900">{value}</dd>
                </div>
              ))}
            </dl>
            {info?.messages?.length ? (
              <div className="mt-4 space-y-2 border-t border-dashed border-mist-200 pt-3">
                {info.messages.slice(0, 3).map((message) => (
                  <p key={message} className="text-[11px] leading-relaxed text-ink-500">
                    {message}
                  </p>
                ))}
              </div>
            ) : null}
          </div>
        </div>
      </div>
    </div>
  );
}
