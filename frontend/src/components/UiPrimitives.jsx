import { useEffect, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Inbox, RefreshCw, X } from "lucide-react";

export function formatDisplayDate(dateStr) {
  if (!dateStr) return "-";
  const parsed = new Date(dateStr);
  if (Number.isNaN(parsed.getTime())) return String(dateStr);
  return parsed.toLocaleDateString("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
  });
}

export function formatPct(val) {
  const num = Number(val ?? 0);
  return `${num.toFixed(1)}%`;
}

export function formatFraudProb(prob) {
  const pct = Math.min(99.9, Math.max(0, Number(prob ?? 0) * 100));
  return `${pct.toFixed(1)}%`;
}

export function formatFullInr(val) {
  const num = Number(val ?? 0);
  return `₹${num.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export function AnimatedNumber({ value, formatter = (v) => Math.round(v).toLocaleString("en-IN") }) {
  const target = Number(value ?? 0);
  const [display, setDisplay] = useState(target);
  const hasAnimated = useRef(false);

  useEffect(() => {
    const reduced =
      typeof window !== "undefined" &&
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    if (reduced || hasAnimated.current || !Number.isFinite(target) || target === 0) {
      setDisplay(target);
      if (target > 0) hasAnimated.current = true;
      return;
    }

    hasAnimated.current = true;
    const duration = 520;
    const start = performance.now();
    let frameId;

    const tick = (now) => {
      const progress = Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(target * eased);
      if (progress < 1) {
        frameId = requestAnimationFrame(tick);
      } else {
        setDisplay(target);
      }
    };

    frameId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frameId);
  }, [target]);

  return <>{formatter(display)}</>;
}

export function SkeletonCards({ count = 4 }) {
  return (
    <div className="kpi-grid" aria-busy="true" aria-label="Loading metrics">
      {Array.from({ length: count }).map((_, idx) => (
        <div key={idx} className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="skeleton" style={{ height: 14, width: "55%" }} />
          <div className="skeleton" style={{ height: 32, width: "70%" }} />
          <div className="skeleton" style={{ height: 12, width: "80%" }} />
        </div>
      ))}
    </div>
  );
}

export function SkeletonBlock({ height = 280 }) {
  return <div className="skeleton" style={{ height, width: "100%" }} aria-busy="true" />;
}

export function SectionError({ title = "Failed to load section", message, onRetry }) {
  return (
    <div className="error-state" role="alert">
      <AlertTriangle size={22} color="#FF5470" />
      <div style={{ fontWeight: 600, fontSize: 14 }}>{title}</div>
      <div style={{ fontSize: 12.5, color: "var(--text-2)", maxWidth: 440 }}>
        {message || "Unable to reach endpoint."}
      </div>
      {onRetry && (
        <button type="button" className="btn btn-sm btn-secondary" onClick={onRetry}>
          <RefreshCw size={13} /> Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({ icon: Icon = Inbox, title, description, actionLabel, onAction }) {
  return (
    <div className="empty-state">
      <Icon size={24} color="#64748F" />
      <div style={{ fontWeight: 600, fontSize: 14 }}>{title}</div>
      {description && (
        <div style={{ fontSize: 12.5, color: "var(--text-2)", maxWidth: 420 }}>{description}</div>
      )}
      {actionLabel && onAction && (
        <button type="button" className="btn btn-sm btn-primary" onClick={onAction}>
          {actionLabel}
        </button>
      )}
    </div>
  );
}

export function RiskRing({
  score = 0,
  size = 148,
  strokeWidth = 11,
  label = "Risk Score",
  level = "LOW",
  invertSemantic = false,
}) {
  const clamped = Math.max(0, Math.min(100, Number(score || 0)));
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (clamped / 100) * circumference;

  let color = "var(--mint)";
  if (invertSemantic) {
    // Higher is better (e.g., Data Quality Score)
    if (clamped < 70) color = "var(--rose)";
    else if (clamped < 90) color = "var(--amber)";
  } else {
    if (level === "HIGH" || clamped >= 70) color = "var(--rose)";
    else if (level === "MEDIUM" || clamped >= 36) color = "var(--amber)";
  }

  return (
    <div
      className="risk-ring-wrap"
      style={{ width: size, height: size }}
      role="img"
      aria-label={`${label}: ${Math.round(clamped)} out of 100`}
    >
      <svg width={size} height={size} className="risk-ring-svg">
        <circle
          className="risk-ring-track"
          cx={size / 2}
          cy={size / 2}
          r={radius}
          strokeWidth={strokeWidth}
        />
        <circle
          className="risk-ring-progress"
          cx={size / 2}
          cy={size / 2}
          r={radius}
          strokeWidth={strokeWidth}
          stroke={color}
          strokeDasharray={circumference}
          strokeDashoffset={offset}
        />
      </svg>
      <div className="risk-ring-center">
        <span className="risk-ring-value mono" style={{ color }}>
          {Math.round(clamped)}
        </span>
        <span className="risk-ring-label">{label}</span>
      </div>
    </div>
  );
}

export function ToastContainer({ toasts, onDismiss }) {
  if (!toasts || toasts.length === 0) return null;
  return (
    <div className="toast-stack" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`toast ${t.tone || "mint"}`} role="status">
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            {t.tone === "rose" ? (
              <AlertTriangle size={16} color="#FF5470" />
            ) : t.tone === "amber" ? (
              <AlertTriangle size={16} color="#FFB224" />
            ) : (
              <CheckCircle2 size={16} color="#2EE6A8" />
            )}
            <span>{t.message}</span>
          </div>
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            style={{ padding: "2px 4px", border: "none" }}
            onClick={() => onDismiss(t.id)}
            aria-label="Dismiss notification"
          >
            <X size={14} />
          </button>
        </div>
      ))}
    </div>
  );
}
