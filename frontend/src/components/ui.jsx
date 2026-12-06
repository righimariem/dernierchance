import {
  AlertTriangle,
  Inbox,
  Loader2,
  RefreshCw,
} from "lucide-react";

export function KpiCard({ label, value, hint, icon: Icon, delay = 0 }) {
  return (
    <div
      className="card group relative overflow-hidden p-5 animate-fade-up"
      style={{ animationDelay: `${delay}ms` }}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-ink-500">
            {label}
          </p>
          <p className="mt-3 text-3xl font-bold tracking-tight text-navy-900">{value}</p>
          {hint ? <p className="mt-1.5 text-xs text-ink-500">{hint}</p> : null}
        </div>
        {Icon ? (
          <span className="grid size-11 shrink-0 place-items-center rounded-xl bg-aqua-500/10 text-aqua-600">
            <Icon size={20} strokeWidth={2} />
          </span>
        ) : null}
      </div>
      <span className="pointer-events-none absolute inset-x-0 bottom-0 h-0.5 bg-gradient-to-r from-transparent via-aqua-400 to-transparent opacity-0 transition-opacity duration-300 group-hover:opacity-100" />
    </div>
  );
}

export function SectionCard({
  title,
  subtitle,
  action,
  children,
  className = "",
  bodyClassName = "",
}) {
  return (
    <section className={`card flex flex-col ${className}`}>
      {title ? (
        <header className="flex flex-wrap items-start justify-between gap-3 border-b border-mist-100 px-5 py-4 sm:px-6">
          <div>
            <h2 className="text-sm font-semibold text-navy-900">{title}</h2>
            {subtitle ? <p className="mt-0.5 text-xs text-ink-500">{subtitle}</p> : null}
          </div>
          {action}
        </header>
      ) : null}
      <div className={`flex-1 px-5 py-5 sm:px-6 ${bodyClassName}`}>{children}</div>
    </section>
  );
}

const BADGE_TONES = {
  neutral: "bg-mist-100 text-ink-500 border-mist-200",
  success: "bg-aqua-500/10 text-aqua-700 border-aqua-500/30",
  danger: "bg-red-50 text-red-600 border-red-200",
  warning: "bg-amber-50 text-amber-700 border-amber-200",
  navy: "bg-navy-900/5 text-navy-800 border-navy-900/15",
};

export function Badge({ children, tone = "neutral", className = "" }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold uppercase tracking-[0.08em] ${
        BADGE_TONES[tone] || BADGE_TONES.neutral
      } ${className}`}
    >
      {children}
    </span>
  );
}

export function Spinner({ size = 16, className = "" }) {
  return <Loader2 size={size} className={`animate-spin ${className}`} />;
}

export function Skeleton({ className = "" }) {
  return <div className={`animate-pulse rounded-lg bg-mist-100 ${className}`} />;
}

export function ErrorPanel({ error, onRetry, title = "Something went wrong" }) {
  const message = error?.message || "Unexpected error.";
  const heading = error?.unavailable ? "Backend unavailable" : title;

  return (
    <div className="card border-red-200 bg-red-50/70 p-5">
      <div className="flex items-start gap-3">
        <span className="grid size-10 shrink-0 place-items-center rounded-xl bg-red-100 text-red-600">
          <AlertTriangle size={18} />
        </span>
        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold text-red-900">{heading}</p>
          <p className="mt-1 break-words text-sm text-red-700">{message}</p>
          {onRetry ? (
            <button
              type="button"
              onClick={onRetry}
              className="mt-3 inline-flex items-center gap-2 rounded-lg border border-red-200 bg-white px-3 py-1.5 text-xs font-semibold text-red-700 transition hover:bg-red-100"
            >
              <RefreshCw size={13} /> Retry
            </button>
          ) : null}
        </div>
      </div>
    </div>
  );
}

export function EmptyState({
  title,
  description,
  icon: Icon = Inbox,
  action,
  className = "",
}) {
  return (
    <div className={`flex flex-col items-center justify-center px-6 py-14 text-center ${className}`}>
      <span className="grid size-14 place-items-center rounded-2xl bg-mist-100 text-ink-500">
        <Icon size={24} />
      </span>
      <p className="mt-4 text-sm font-semibold text-navy-900">{title}</p>
      {description ? (
        <p className="mt-1 max-w-sm text-sm text-ink-500">{description}</p>
      ) : null}
      {action ? <div className="mt-5">{action}</div> : null}
    </div>
  );
}

export function StatusDot({ tone = "neutral" }) {
  const colors = {
    success: "bg-aqua-500",
    danger: "bg-red-500",
    warning: "bg-amber-400",
    neutral: "bg-mist-300",
  };
  return (
    <span
      className={`inline-block size-2 rounded-full ${colors[tone] || colors.neutral} ${
        tone === "success" ? "animate-soft-pulse" : ""
      }`}
    />
  );
}
