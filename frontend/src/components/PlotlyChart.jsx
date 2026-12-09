import { useEffect, useRef, useState } from "react";
import Plotly from "plotly.js-dist-min";

const REMOVED_MODEBAR_BUTTONS = [
  "zoom2d",
  "pan2d",
  "select2d",
  "lasso2d",
  "zoomIn2d",
  "zoomOut2d",
  "autoScale2d",
  "resetScale2d",
  "hoverClosestCartesian",
  "hoverCompareCartesian",
  "toggleSpikelines",
];

export default function PlotlyChart({
  data,
  layout = {},
  desktopHeight = 320,
  mobileHeight = 260,
  unifiedHover = true,
}) {
  const containerRef = useRef(null);
  const [isMobile, setIsMobile] = useState(
    typeof window !== "undefined" ? window.innerWidth <= 640 : false
  );

  useEffect(() => {
    if (typeof window === "undefined") return;
    const mq = window.matchMedia("(max-width: 640px)");
    const onChange = (e) => setIsMobile(e.matches);
    setIsMobile(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  const chartHeight = isMobile ? mobileHeight : desktopHeight;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const baseAxis = {
      gridcolor: "rgba(148, 163, 184, 0.08)",
      zeroline: false,
      tickfont: { color: "#A7B3CF", size: 11 },
      titlefont: { color: "#64748F", size: 11 },
      automargin: true,
    };

    const mergedLayout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: "#A7B3CF", family: "Inter, system-ui, sans-serif", size: 12 },
      margin: { t: 24, r: 16, b: 40, l: 52 },
      hovermode: unifiedHover ? "x unified" : "closest",
      hoverlabel: {
        bgcolor: "#121B30",
        bordercolor: "rgba(148, 163, 184, 0.28)",
        font: {
          color: "#EEF2FF",
          family: "JetBrains Mono, ui-monospace, monospace",
          size: 12,
        },
      },
      ...layout,
      xaxis: { ...baseAxis, ...(layout.xaxis || {}) },
      yaxis: { ...baseAxis, ...(layout.yaxis || {}) },
    };

    Plotly.react(el, data, mergedLayout, {
      responsive: true,
      displayModeBar: true,
      displaylogo: false,
      modeBarButtonsToRemove: REMOVED_MODEBAR_BUTTONS,
    });

    const observer = new ResizeObserver(() => {
      if (el) Plotly.Plots.resize(el);
    });
    observer.observe(el);

    return () => observer.disconnect();
  }, [data, layout, chartHeight, unifiedHover]);

  return <div ref={containerRef} style={{ width: "100%", height: chartHeight }} />;
}
