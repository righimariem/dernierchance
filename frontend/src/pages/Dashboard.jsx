import { useCallback } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Briefcase,
  Database,
  Layers,
  Percent,
  UserCheck,
  UserX,
} from "lucide-react";

import { getAnalyticsOverview } from "../services/api";
import useApiQuery from "../hooks/useApiQuery";
import { ErrorPanel, KpiCard, SectionCard, Skeleton } from "../components/ui";
import { formatDecimal, formatNumber, formatPercent } from "../lib/format";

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

function SummaryRow({ label, value }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-dashed border-mist-200 py-2.5 last:border-0">
      <span className="text-xs text-ink-500">{label}</span>
      <span className="text-sm font-semibold text-navy-900">{value}</span>
    </div>
  );
}

function ChartSkeleton({ height = 260 }) {
  return (
    <div className="space-y-3">
      <Skeleton className="h-3 w-24" />
      <Skeleton style={{ height }} className="w-full" />
      <Skeleton className="h-3 w-40" />
    </div>
  );
}

export default function Dashboard() {
  const fetcher = useCallback(() => getAnalyticsOverview(), []);
  const { data, error, loading, reload } = useApiQuery(fetcher);

  if (error) {
    return (
      <div className="space-y-5">
        <ErrorPanel error={error} onRetry={reload} title="Could not load dataset analytics" />
        <p className="text-xs text-ink-500">
          The dashboard reads <code className="rounded bg-mist-100 px-1.5 py-0.5">/api/analytics/overview</code>,
          computed live from <code className="rounded bg-mist-100 px-1.5 py-0.5">data/bank_marketing_clean.csv</code>.
        </p>
      </div>
    );
  }

  if (loading || !data) {
    return (
      <div className="space-y-5">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {[0, 1, 2, 3].map((index) => (
            <div key={index} className="card p-5">
              <Skeleton className="h-3 w-24" />
              <Skeleton className="mt-4 h-8 w-28" />
              <Skeleton className="mt-2 h-3 w-20" />
            </div>
          ))}
        </div>
        <div className="grid gap-5 lg:grid-cols-5">
          <div className="card p-6 lg:col-span-2">
            <ChartSkeleton height={220} />
          </div>
          <div className="card p-6 lg:col-span-3">
            <ChartSkeleton height={220} />
          </div>
        </div>
      </div>
    );
  }

  const { dataset, target, previous_contact: previousContact } = data;
  const distribution = target.distribution.map((entry) => ({
    key: entry.label,
    name: entry.label === "yes" ? "Subscribed" : "Not subscribed",
    value: entry.count,
    rate: entry.rate,
  }));
  const jobData = data.subscription_rate_by_job;
  const poutcomeData = data.subscription_rate_by_poutcome;
  const monthData = data.subscription_rate_by_month;
  const ageData = data.age_distribution;
  const topAgeBracket = [...ageData].sort((a, b) => b.rate - a.rate)[0];

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-4 animate-fade-up sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard
          label="Total observations"
          value={formatNumber(dataset.total_observations)}
          hint={`${formatNumber(dataset.duplicate_rows_removed)} duplicates removed`}
          icon={Database}
          delay={0}
        />
        <KpiCard
          label="Subscription rate"
          value={formatPercent(target.subscription_rate)}
          hint="Customers who said yes"
          icon={Percent}
          delay={60}
        />
        <KpiCard
          label="Subscribed (yes)"
          value={formatNumber(target.yes)}
          hint={`${formatPercent(target.yes / target.total, 2)} of the dataset`}
          icon={UserCheck}
          delay={120}
        />
        <KpiCard
          label="Not subscribed (no)"
          value={formatNumber(target.no)}
          hint={`${formatPercent(target.no / target.total, 2)} of the dataset`}
          icon={UserX}
          delay={180}
        />
      </div>

      <div className="grid gap-5 lg:grid-cols-5">
        <SectionCard
          title="Target distribution"
          subtitle="Term deposit subscription (y)"
          className="animate-fade-up lg:col-span-2"
        >
          <div className="relative h-[210px]">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={distribution}
                  dataKey="value"
                  nameKey="name"
                  innerRadius={68}
                  outerRadius={96}
                  paddingAngle={2}
                  stroke="none"
                >
                  {distribution.map((entry) => (
                    <Cell
                      key={entry.key}
                      fill={entry.key === "yes" ? "#14b8a6" : "#cfd8e3"}
                    />
                  ))}
                </Pie>
                <Tooltip
                  formatter={(value, name) => [`${formatNumber(value)} customers`, name]}
                  {...TOOLTIP_STYLE}
                />
              </PieChart>
            </ResponsiveContainer>
            <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
              <span className="text-[10px] font-semibold uppercase tracking-[0.16em] text-ink-500">
                Yes rate
              </span>
              <span className="text-2xl font-bold text-navy-900">
                {formatPercent(target.subscription_rate)}
              </span>
            </div>
          </div>
          <div className="mt-4 space-y-2">
            {distribution.map((entry) => (
              <div key={entry.key} className="flex items-center justify-between gap-3">
                <span className="flex items-center gap-2 text-sm text-navy-800">
                  <span
                    className="size-2.5 rounded-full"
                    style={{ backgroundColor: entry.key === "yes" ? "#14b8a6" : "#cfd8e3" }}
                  />
                  {entry.name}
                </span>
                <span className="text-sm font-semibold text-navy-900">
                  {formatNumber(entry.value)}
                  <span className="ml-2 text-xs font-medium text-ink-500">
                    {formatPercent(entry.rate)}
                  </span>
                </span>
              </div>
            ))}
          </div>
        </SectionCard>

        <SectionCard
          title="Previous campaign outcome"
          subtitle="Subscription rate by the result of the previous campaign"
          className="animate-fade-up lg:col-span-3"
        >
          <div style={{ height: 190 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={poutcomeData}
                layout="vertical"
                margin={{ top: 4, right: 24, bottom: 0, left: 8 }}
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
                  dataKey="label"
                  width={104}
                  tick={AXIS_TICK}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(value) => [formatPercent(value), "Subscription rate"]}
                  cursor={{ fill: "rgba(20, 184, 166, 0.06)" }}
                  {...TOOLTIP_STYLE}
                />
                <Bar dataKey="rate" radius={[0, 8, 8, 0]} barSize={20}>
                  {poutcomeData.map((entry) => (
                    <Cell
                      key={entry.label}
                      fill={entry.label === "success" ? "#0d9488" : "#2dd4bf"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          {previousContact ? (
            <div className="mt-4 grid gap-3 sm:grid-cols-2">
              <div className="rounded-xl bg-navy-900 p-3.5 text-white">
                <p className="text-[10px] font-semibold uppercase tracking-[0.14em] text-aqua-300">
                  Previously contacted
                </p>
                <p className="mt-1 text-xl font-bold">
                  {formatPercent(previousContact.rate_contacted)}
                </p>
                <p className="text-[11px] text-white/60">
                  {formatNumber(previousContact.contacted)} customers
                </p>
              </div>
              <div className="rounded-xl bg-mist-50 p-3.5">
                <p className="text-[10px] font-semibold uppercase tracking-[0.14em] text-ink-500">
                  Never contacted
                </p>
                <p className="mt-1 text-xl font-bold text-navy-900">
                  {formatPercent(previousContact.rate_not_contacted)}
                </p>
                <p className="text-[11px] text-ink-500">
                  {formatNumber(previousContact.not_contacted)} customers
                </p>
              </div>
            </div>
          ) : null}
        </SectionCard>
      </div>

      <div className="grid gap-5 lg:grid-cols-5">
        <SectionCard
          title="Subscription rate by profession"
          subtitle="Share of customers who subscribed, per job"
          className="lg:col-span-3"
          action={
            <span className="flex items-center gap-1.5 text-xs text-ink-500">
              <Briefcase size={13} /> {jobData.length} professions
            </span>
          }
        >
          <div style={{ height: Math.max(280, jobData.length * 30) }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={jobData}
                layout="vertical"
                margin={{ top: 4, right: 36, bottom: 0, left: 8 }}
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
                  dataKey="label"
                  width={104}
                  tick={AXIS_TICK}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(value, name, item) => [
                    `${formatPercent(value)} · ${formatNumber(item.payload.yes)} of ${formatNumber(item.payload.total)}`,
                    "Subscribed",
                  ]}
                  cursor={{ fill: "rgba(20, 184, 166, 0.06)" }}
                  {...TOOLTIP_STYLE}
                />
                <Bar dataKey="rate" fill="#14b8a6" radius={[0, 8, 8, 0]} barSize={14} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard
          title="Subscription rate by age"
          subtitle="Age brackets of the contacted customers"
          className="lg:col-span-2"
        >
          <div style={{ height: 250 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={ageData} margin={{ top: 8, right: 8, bottom: 0, left: -16 }}>
                <CartesianGrid vertical={false} stroke="#eef2f7" />
                <XAxis dataKey="label" tick={AXIS_TICK} axisLine={false} tickLine={false} />
                <YAxis
                  tickFormatter={(value) => formatPercent(value, 0)}
                  tick={AXIS_TICK}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(value) => [formatPercent(value), "Subscription rate"]}
                  cursor={{ fill: "rgba(20, 184, 166, 0.06)" }}
                  {...TOOLTIP_STYLE}
                />
                <Bar dataKey="rate" fill="#2dd4bf" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          {topAgeBracket ? (
            <p className="mt-3 text-xs text-ink-500">
              The {topAgeBracket.label} bracket converts at {formatPercent(topAgeBracket.rate)}, versus{" "}
              {formatPercent(target.subscription_rate)} across the whole dataset.
            </p>
          ) : null}
        </SectionCard>
      </div>

      <div className="grid gap-5 lg:grid-cols-5">
        <SectionCard
          title="Seasonality of subscriptions"
          subtitle="Subscription rate by month of contact"
          className="lg:col-span-3"
        >
          <div style={{ height: 240 }}>
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={monthData} margin={{ top: 8, right: 8, bottom: 0, left: -16 }}>
                <defs>
                  <linearGradient id="monthFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#14b8a6" stopOpacity={0.35} />
                    <stop offset="100%" stopColor="#14b8a6" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid vertical={false} stroke="#eef2f7" />
                <XAxis dataKey="label" tick={AXIS_TICK} axisLine={false} tickLine={false} />
                <YAxis
                  tickFormatter={(value) => formatPercent(value, 0)}
                  tick={AXIS_TICK}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(value) => [formatPercent(value), "Subscription rate"]}
                  {...TOOLTIP_STYLE}
                />
                <Area
                  type="monotone"
                  dataKey="rate"
                  stroke="#0d9488"
                  strokeWidth={2.5}
                  fill="url(#monthFill)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard
          title="Dataset summary"
          subtitle="Source of every number in this application"
          className="lg:col-span-2"
          action={
            <span className="flex items-center gap-1.5 text-xs text-ink-500">
              <Layers size={13} /> UCI
            </span>
          }
        >
          <div>
            <SummaryRow label="Source observations" value={formatNumber(dataset.source_observations)} />
            <SummaryRow label="Duplicates removed" value={formatNumber(dataset.duplicate_rows_removed)} />
            <SummaryRow label="Training rows" value={formatNumber(dataset.train_observations)} />
            <SummaryRow label="Test rows" value={formatNumber(dataset.test_observations)} />
            <SummaryRow label="Input features" value={formatNumber(dataset.input_features)} />
            <SummaryRow label="Missing values" value={formatNumber(dataset.missing_values)} />
            <SummaryRow label="Target column" value={`${dataset.target_column} (yes / no)`} />
          </div>
          <p className="mt-3 truncate rounded-lg bg-mist-50 px-2.5 py-2 text-[11px] text-ink-500">
            {data.meta.source_file_relative}
          </p>
        </SectionCard>
      </div>

      <div className="grid gap-5 lg:grid-cols-5">
        <SectionCard
          title="Numeric feature summary"
          subtitle="pdays is excluded: 999 is a sentinel for “never contacted”"
          className="lg:col-span-3"
        >
          <div className="overflow-x-auto">
            <table className="w-full min-w-[520px] text-left text-sm">
              <thead>
                <tr className="border-b border-mist-200 text-[11px] uppercase tracking-[0.08em] text-ink-500">
                  <th className="py-2 pr-3 font-semibold">Feature</th>
                  <th className="px-3 py-2 text-right font-semibold">Mean</th>
                  <th className="px-3 py-2 text-right font-semibold">Median</th>
                  <th className="px-3 py-2 text-right font-semibold">Min</th>
                  <th className="py-2 pl-3 text-right font-semibold">Max</th>
                </tr>
              </thead>
              <tbody>
                {data.numeric_summary.map((row) => (
                  <tr key={row.feature} className="border-b border-mist-100 last:border-0">
                    <td className="py-2.5 pr-3 font-medium text-navy-800">{row.feature}</td>
                    <td className="px-3 py-2.5 text-right text-navy-900">{formatDecimal(row.mean)}</td>
                    <td className="px-3 py-2.5 text-right text-ink-500">{formatDecimal(row.median)}</td>
                    <td className="px-3 py-2.5 text-right text-ink-500">{formatDecimal(row.min, 2)}</td>
                    <td className="py-2.5 pl-3 text-right text-ink-500">{formatDecimal(row.max, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>

        <SectionCard
          title="Data quality"
          subtitle="'unknown' values kept by the pipeline"
          className="lg:col-span-2"
        >
          <div className="space-y-2.5">
            {dataset.unknown_value_features.map((row) => (
              <div key={row.feature} className="flex items-center gap-3">
                <span className="w-24 shrink-0 text-xs font-medium text-navy-800">
                  {row.feature}
                </span>
                <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-mist-100">
                  <div
                    className="h-full rounded-full bg-aqua-500"
                    style={{ width: `${Math.min(100, row.percentage * 2)}%` }}
                  />
                </div>
                <span className="w-16 text-right text-xs text-ink-500">
                  {formatNumber(row.count)}
                </span>
              </div>
            ))}
          </div>
          <p className="mt-4 text-xs leading-relaxed text-ink-500">
            These values are real category levels: the saved preprocessing pipeline imputes
            categoricals with the most frequent level and numerics with the median, so no row
            is dropped before scoring.
          </p>
        </SectionCard>
      </div>
    </div>
  );
}
