import { useCallback } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Award,
  Grid3x3,
  Sigma,
  Target,
  TrendingUp,
  Zap,
} from "lucide-react";

import { getModelPerformance } from "../services/api";
import useApiQuery from "../hooks/useApiQuery";
import {
  Badge,
  ErrorPanel,
  KpiCard,
  SectionCard,
  Skeleton,
} from "../components/ui";
import { formatNumber, formatPercent } from "../lib/format";

const TOOLTIP_STYLE = {
  contentStyle: {
    borderRadius: 12,
    border: "1px solid #e2e8f0",
    boxShadow: "0 16px 36px -24px rgba(8, 24, 46, 0.55)",
    fontSize: 12,
  },
  labelStyle: { color: "#08182e", fontWeight: 600, marginBottom: 2 },
};

const AXIS_TICK = { fontSize: 11, fill: "#64748b" };

function MetricChart({ metric, models, bestModel }) {
  const height = Math.max(190, models.length * 34 + 16);
  return (
    <SectionCard
      title={`${metric.label} comparison`}
      subtitle="Higher is better · held-out test set"
      action={
        bestModel ? (
          <span className="flex items-center gap-1.5 text-[11px] font-semibold text-aqua-700">
            <Award size={13} /> {bestModel}
          </span>
        ) : null
      }
    >
      <div style={{ height }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={models}
            layout="vertical"
            margin={{ top: 0, right: 36, bottom: 0, left: 4 }}
          >
            <CartesianGrid horizontal={false} stroke="#eef2f7" />
            <XAxis
              type="number"
              tickFormatter={(value) => formatPercent(value, 0)}
              tick={AXIS_TICK}
              axisLine={false}
              tickLine={false}
            />
            <YAxis
              type="category"
              dataKey="name"
              width={124}
              tick={AXIS_TICK}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip
              formatter={(value) => [formatPercent(value, 2), metric.label]}
              cursor={{ fill: "rgba(20, 184, 166, 0.06)" }}
              {...TOOLTIP_STYLE}
            />
            <Bar dataKey={metric.key} radius={[0, 6, 6, 0]} barSize={13}>
              {models.map((model) => (
                <Cell
                  key={`${metric.key}-${model.name}`}
                  fill={model.name === bestModel ? "#0d9488" : "#5eead4"}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </SectionCard>
  );
}

export default function Performance() {
  const fetcher = useCallback(() => getModelPerformance(), []);
  const { data, error, loading, reload } = useApiQuery(fetcher);

  if (error) {
    return (
      <div className="space-y-5">
        <ErrorPanel error={error} onRetry={reload} title="Could not load model performance" />
        <p className="text-xs text-ink-500">
          Metrics come from <code className="rounded bg-mist-100 px-1.5 py-0.5">reports/model_comparison.csv</code>{" "}
          and <code className="rounded bg-mist-100 px-1.5 py-0.5">backend/evaluation/model_evaluation.json</code>.
        </p>
      </div>
    );
  }

  if (loading || !data) {
    return (
      <div className="space-y-5">
        <div className="card p-6">
          <Skeleton className="h-4 w-40" />
          <Skeleton className="mt-3 h-3 w-full max-w-xl" />
        </div>
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {[0, 1, 2, 3].map((index) => (
            <div key={index} className="card p-5">
              <Skeleton className="h-3 w-24" />
              <Skeleton className="mt-4 h-8 w-24" />
            </div>
          ))}
        </div>
        <div className="card p-6">
          <Skeleton className="h-64 w-full" />
        </div>
      </div>
    );
  }

  const bestByMetric = {
    accuracy: data.best.by_accuracy?.model,
    precision: data.best.by_precision?.model,
    recall: data.best.by_recall?.model,
    f1: data.best.by_f1?.model,
  };
  const confusionModel =
    data.models.find(
      (model) => model.confusion_matrix && model.name === bestByMetric.f1,
    ) || data.models.find((model) => model.confusion_matrix);
  const crossValidation = data.cross_validation;

  return (
    <div className="space-y-5">
      <div
        className={`card p-5 animate-fade-up ${
          data.is_final
            ? "border-aqua-500/30 bg-aqua-500/[0.06]"
            : "border-amber-200 bg-amber-50/70"
        }`}
      >
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-3xl">
            <Badge tone={data.is_final ? "success" : "warning"}>
              {data.is_final ? "Final metrics" : "Initial metrics"}
            </Badge>
            <h2 className="mt-2 text-base font-semibold text-navy-900">{data.status_label}</h2>
            {data.note ? (
              <p className="mt-1.5 text-sm leading-relaxed text-ink-500">{data.note}</p>
            ) : null}
            <p className="mt-2 text-xs text-ink-500">
              Source: {data.source} · {formatNumber(data.test_set.observations)} test rows ·
              target evaluated on the positive class (yes)
            </p>
          </div>
          <div className="rounded-xl border border-mist-200 bg-white px-4 py-3 text-right">
            <p className="text-[10px] font-semibold uppercase tracking-[0.14em] text-ink-500">
              Evaluation
            </p>
            <p className="mt-1 text-sm font-semibold text-navy-900">
              {data.evaluated_at || "Not dated"}
            </p>
            <p className="mt-0.5 text-[11px] text-ink-500">
              {data.models.length} models compared
            </p>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard
          label="Best F1-score"
          value={data.best.by_f1 ? formatPercent(data.best.by_f1.value, 2) : "—"}
          hint={data.best.by_f1?.model || "Not available"}
          icon={Award}
          delay={0}
        />
        <KpiCard
          label="Best accuracy"
          value={data.best.by_accuracy ? formatPercent(data.best.by_accuracy.value, 2) : "—"}
          hint={data.best.by_accuracy?.model || "Not available"}
          icon={Target}
          delay={60}
        />
        <KpiCard
          label="Best recall"
          value={data.best.by_recall ? formatPercent(data.best.by_recall.value, 2) : "—"}
          hint={data.best.by_recall?.model || "Not available"}
          icon={Zap}
          delay={120}
        />
        <KpiCard
          label="Test observations"
          value={formatNumber(data.test_set.observations)}
          hint={`${formatNumber(data.test_set.positives)} subscribed · ${formatNumber(data.test_set.negatives)} not`}
          icon={Sigma}
          delay={180}
        />
      </div>

      <SectionCard
        title="Model comparison"
        subtitle={`All ${data.models.length} classifiers on the same held-out test set`}
        action={<Badge tone="navy">{data.models.length} models</Badge>}
      >
        <div className="overflow-x-auto">
          <table className="w-full min-w-[720px] text-left text-sm">
            <thead>
              <tr className="border-b border-mist-200 text-[11px] uppercase tracking-[0.08em] text-ink-500">
                <th className="py-2.5 pr-3 font-semibold">Model</th>
                <th className="px-3 py-2.5 text-right font-semibold">Accuracy</th>
                <th className="px-3 py-2.5 text-right font-semibold">Precision</th>
                <th className="px-3 py-2.5 text-right font-semibold">Recall</th>
                <th className="px-3 py-2.5 text-right font-semibold">F1-score</th>
                <th className="py-2.5 pl-3 text-right font-semibold">Best</th>
              </tr>
            </thead>
            <tbody>
              {data.models.map((model) => (
                <tr
                  key={model.name}
                  className="border-b border-mist-100 transition last:border-0 hover:bg-mist-50/80"
                >
                  <td className="py-3 pr-3 font-semibold text-navy-900">{model.name}</td>
                  {["accuracy", "precision", "recall", "f1"].map((key) => {
                    const isBest = bestByMetric[key] === model.name;
                    return (
                      <td
                        key={key}
                        className={`px-3 py-3 text-right tabular-nums ${
                          isBest ? "font-bold text-aqua-700" : "text-navy-800"
                        }`}
                      >
                        {formatPercent(model[key], 2)}
                        {isBest ? <span className="ml-1 text-aqua-500">●</span> : null}
                      </td>
                    );
                  })}
                  <td className="py-3 pl-3">
                    <div className="flex flex-wrap justify-end gap-1">
                      {Object.entries(bestByMetric)
                        .filter(([, name]) => name === model.name)
                        .map(([key]) => (
                          <span
                            key={key}
                            className="rounded-md bg-aqua-500/10 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-aqua-700"
                          >
                            {key}
                          </span>
                        ))}
                    </div>
                  </td>
                </tr>
              ))}
              {data.baseline ? (
                <tr className="text-ink-500">
                  <td className="py-3 pr-3 italic">{data.baseline.name}</td>
                  {["accuracy", "precision", "recall", "f1"].map((key) => (
                    <td key={key} className="px-3 py-3 text-right tabular-nums">
                      {formatPercent(data.baseline[key], 2)}
                    </td>
                  ))}
                  <td className="py-3 pl-3 text-right text-[10px] uppercase tracking-wide">
                    reference
                  </td>
                </tr>
              ) : null}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-ink-500">
          The baseline always predicts “no” — its accuracy reflects the class imbalance
          (88.7% negatives) and shows why F1-score and recall matter more here.
        </p>
      </SectionCard>

      <div className="grid gap-5 xl:grid-cols-2">
        {data.metrics.map((metric) => (
          <MetricChart
            key={metric.key}
            metric={metric}
            models={data.models}
            bestModel={bestByMetric[metric.key]}
          />
        ))}
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <SectionCard
          title="Confusion matrix"
          subtitle={
            confusionModel
              ? `${confusionModel.name} · test set`
              : "Not available for the reported models"
          }
          action={
            <span className="flex items-center gap-1.5 text-xs text-ink-500">
              <Grid3x3 size={13} /> 2 × 2
            </span>
          }
          className="lg:col-span-2"
        >
          {confusionModel ? (
            <div>
              <div className="grid grid-cols-[88px_1fr_1fr] gap-2 text-center text-xs">
                <div />
                <div className="pb-1 text-[10px] font-semibold uppercase tracking-[0.12em] text-ink-500">
                  Predicted no
                </div>
                <div className="pb-1 text-[10px] font-semibold uppercase tracking-[0.12em] text-ink-500">
                  Predicted yes
                </div>

                <div className="flex items-center text-[10px] font-semibold uppercase tracking-[0.12em] text-ink-500">
                  Actual no
                </div>
                <div className="rounded-xl bg-navy-900 px-3 py-6 text-white">
                  <p className="text-2xl font-bold">
                    {formatNumber(confusionModel.confusion_matrix.tn)}
                  </p>
                  <p className="mt-1 text-[10px] uppercase tracking-wide text-white/60">
                    True negative
                  </p>
                </div>
                <div className="rounded-xl bg-amber-50 px-3 py-6 text-amber-800">
                  <p className="text-2xl font-bold">
                    {formatNumber(confusionModel.confusion_matrix.fp)}
                  </p>
                  <p className="mt-1 text-[10px] uppercase tracking-wide text-amber-700/80">
                    False positive
                  </p>
                </div>

                <div className="flex items-center text-[10px] font-semibold uppercase tracking-[0.12em] text-ink-500">
                  Actual yes
                </div>
                <div className="rounded-xl bg-amber-50 px-3 py-6 text-amber-800">
                  <p className="text-2xl font-bold">
                    {formatNumber(confusionModel.confusion_matrix.fn)}
                  </p>
                  <p className="mt-1 text-[10px] uppercase tracking-wide text-amber-700/80">
                    False negative
                  </p>
                </div>
                <div className="rounded-xl bg-aqua-500 px-3 py-6 text-navy-950">
                  <p className="text-2xl font-bold">
                    {formatNumber(confusionModel.confusion_matrix.tp)}
                  </p>
                  <p className="mt-1 text-[10px] uppercase tracking-wide text-navy-900/70">
                    True positive
                  </p>
                </div>
              </div>
              <p className="mt-4 text-xs leading-relaxed text-ink-500">
                The {confusionModel.name} catches{" "}
                <strong className="text-navy-900">
                  {formatNumber(confusionModel.confusion_matrix.tp)}
                </strong>{" "}
                of{" "}
                {formatNumber(
                  confusionModel.confusion_matrix.tp + confusionModel.confusion_matrix.fn,
                )}{" "}
                real subscribers ({formatPercent(confusionModel.recall, 2)} recall) while{" "}
                {formatNumber(confusionModel.confusion_matrix.fp)} non-subscribers are contacted
                unnecessarily.
              </p>
            </div>
          ) : (
            <p className="py-8 text-center text-sm text-ink-500">
              No confusion matrix has been recorded for the evaluated models yet.
            </p>
          )}
        </SectionCard>

        <SectionCard
          title="Cross-validation"
          subtitle={crossValidation ? `${crossValidation.folds}-fold · ${crossValidation.model}` : "Not available"}
          action={
            <span className="flex items-center gap-1.5 text-xs text-ink-500">
              <TrendingUp size={13} /> CV
            </span>
          }
        >
          {crossValidation ? (
            <>
              <div className="grid grid-cols-2 gap-2.5">
                {[
                  ["Accuracy", crossValidation.accuracy],
                  ["Precision", crossValidation.precision],
                  ["Recall", crossValidation.recall],
                  ["F1-score", crossValidation.f1],
                ].map(([label, value]) => (
                  <div key={label} className="rounded-xl bg-mist-50 px-3 py-2.5">
                    <p className="text-[10px] font-semibold uppercase tracking-[0.1em] text-ink-500">
                      {label}
                    </p>
                    <p className="mt-1 text-lg font-bold text-navy-900">
                      {formatPercent(value, 2)}
                    </p>
                  </div>
                ))}
              </div>
              {crossValidation.note ? (
                <p className="mt-3 text-xs leading-relaxed text-ink-500">{crossValidation.note}</p>
              ) : null}
              {crossValidation.strategy ? (
                <p className="mt-2 font-mono text-[10px] text-ink-500">
                  {crossValidation.strategy}
                </p>
              ) : null}
            </>
          ) : (
            <p className="py-6 text-center text-sm text-ink-500">
              Cross-validation results have not been recorded yet.
            </p>
          )}
        </SectionCard>
      </div>

      <div className="card border-mist-200 bg-mist-50/60 p-5">
        <div className="flex items-start gap-3">
          <span className="grid size-9 shrink-0 place-items-center rounded-xl bg-white text-ink-500 ring-1 ring-mist-200">
            <Award size={16} />
          </span>
          <div>
            <p className="text-sm font-semibold text-navy-900">Reading these numbers</p>
            <p className="mt-1 text-xs leading-relaxed text-ink-500">
              Accuracy alone is misleading with 11.3% positives: the “no” baseline reaches 88.7%.
              Precision answers “of the customers we contact, how many subscribe?”, recall answers
              “of the real subscribers, how many do we reach?”. {data.probability_note || ""}
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
