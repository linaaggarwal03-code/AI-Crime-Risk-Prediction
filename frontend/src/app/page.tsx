"use client";

import React, { useState, useEffect, useCallback } from "react";
import dynamic from "next/dynamic";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts";

import analysisData from "../data/analysisData.json";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

const RISK_TIER_STYLES: Record<
  string,
  { badge: string; border: string; bg: string; text: string }
> = {
  Low: {
    badge: "bg-[#E8E4DA] text-[#047857] border-[#047857]",
    border: "border-[#047857]",
    bg: "bg-[#E8E4DA]",
    text: "text-[#047857]",
  },
  Moderate: {
    badge: "bg-[#E8E4DA] text-[#B45309] border-[#B45309]",
    border: "border-[#B45309]",
    bg: "bg-[#E8E4DA]",
    text: "text-[#B45309]",
  },
  High: {
    badge: "bg-[#E8E4DA] text-[#C2410C] border-[#C2410C]",
    border: "border-[#C2410C]",
    bg: "bg-[#E8E4DA]",
    text: "text-[#C2410C]",
  },
  "Very High": {
    badge: "bg-[#111111] text-[#EFECE6] border-[#B91C1C]",
    border: "border-[#B91C1C]",
    bg: "bg-[#E8E4DA]",
    text: "text-[#B91C1C]",
  },
};

const CrimeMap = dynamic(() => import("../components/CrimeMap"), {
  ssr: false,
  loading: () => (
    <div className="w-full h-full min-h-[460px] flex flex-col items-center justify-center gap-2 bg-[#E6E2D8] border border-[#D6D1C7] text-xs font-bold uppercase text-[#444444]">
      <span>Loading Chicago Crime Map...</span>
    </div>
  ),
});

export default function DashboardPage() {
  const [activeTab, setActiveTab] = useState<
    "dashboard" | "map" | "hotspots" | "analytics" | "prediction" | "methodology" | "governance"
  >("dashboard");

  // Map & filter states
  const [selectedCluster, setSelectedCluster] = useState<any>(null);
  const [clusterFilter, setClusterFilter] = useState<number | null>(null);
  const [categoryFilter, setCategoryFilter] = useState<string>("");
  const [timeWindowFilter, setTimeWindowFilter] = useState<string>("");
  const [mapIncidents, setMapIncidents] = useState<any[]>([]);
  const [loadingMapIncidents, setLoadingMapIncidents] = useState<boolean>(false);

  // Interactive Map: ML Hotspots (617-Cluster System), KDE Surface & Layer Toggles
  const [mapAreaId, setMapAreaId] = useState<number>(8);
  const [mlMapHotspots, setMlMapHotspots] = useState<any[]>([]);
  const [mlMapMeta, setMlMapMeta] = useState<{
    total_matching_clusters: number;
    dominant_clusters_count: number;
    cross_boundary_clusters_count: number;
  } | null>(null);
  const [loadingMlHotspots, setLoadingMlHotspots] = useState<boolean>(false);
  const [mlMapError, setMlMapError] = useState<string | null>(null);
  const [showIncidentsLayer, setShowIncidentsLayer] = useState<boolean>(true);
  const [showSpatialClustersLayer, setShowSpatialClustersLayer] = useState<boolean>(true);
  const [showMlHotspotsLayer, setShowMlHotspotsLayer] = useState<boolean>(true);
  const [showKdeLayer, setShowKdeLayer] = useState<boolean>(false);

  // Hotspot sub-tab
  const [hotspotSubTab, setHotspotSubTab] = useState<"clusters" | "experiments" | "params">("clusters");
  const [clusterSearchQuery, setClusterSearchQuery] = useState<string>("");

  // ML Community Area risk prediction form (POST /api/predict)
  const [mlAreaId, setMlAreaId] = useState<number>(8);
  const [mlDate, setMlDate] = useState<string>("2024-06-15");
  const [mlIncludeHotspots, setMlIncludeHotspots] = useState<boolean>(true);
  const [mlPredResult, setMlPredResult] = useState<any>(null);
  const [isMlPredicting, setIsMlPredicting] = useState<boolean>(false);
  const [mlPredError, setMlPredError] = useState<string | null>(null);
  const [mlServiceReady, setMlServiceReady] = useState<boolean>(false);
  const [availableAreas, setAvailableAreas] = useState<number[]>(
    Array.from({ length: 77 }, (_, idx) => idx + 1)
  );
  const [modelInfo, setModelInfo] = useState<any>(null);

  // Spatial proximity risk prediction form (POST /api/predict-risk)
  const [predLat, setPredLat] = useState<number>(41.8781);
  const [predLon, setPredLon] = useState<number>(-87.6298);
  const [predDate, setPredDate] = useState<string>("2026-11-25");
  const [predTime, setPredTime] = useState<string>("14:30");
  const [predResult, setPredResult] = useState<any>(null);
  const [isPredicting, setIsPredicting] = useState<boolean>(false);
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [predHistory, setPredHistory] = useState<any[]>([]);
  const [historyBackend, setHistoryBackend] = useState<string>("SQLite");
  const [historyTypeFilter, setHistoryTypeFilter] = useState<
    "all" | "ml_forecast" | "spatial_proximity"
  >("all");

  const fallbackData = analysisData as any;
  const [summary, setSummary] = useState<any>(fallbackData.summary);
  const [clusters, setClusters] = useState<any[]>(fallbackData.clusters || []);
  const [experiments, setExperiments] = useState<any[]>(fallbackData.experiments || []);
  const [spatial_temporal, setSpatialTemporal] = useState<any>(
    fallbackData.spatial_temporal
  );
  const [kdeSurface, setKdeSurface] = useState<any>(null);
  const [kdeMeta, setKdeMeta] = useState<{
    grid_size: number;
    bandwidth_meters: number;
    target_year: number;
  } | null>(null);
  const [analyticsDataSource, setAnalyticsDataSource] = useState<
    "loading" | "live" | "fallback"
  >("loading");
  const [analyticsError, setAnalyticsError] = useState<string | null>(null);
  const eda = fallbackData.eda;

  const kpis = summary.results_summary;
  const params = summary.selected_hyperparameters;

  const clusterEnvelope =
    clusters.length > 0
      ? {
          minLat: Math.min(...clusters.map((c: any) => c.min_latitude)),
          maxLat: Math.max(...clusters.map((c: any) => c.max_latitude)),
        }
      : null;

  const mapCategories: string[] =
    Array.isArray(spatial_temporal?.category_hotspot_profiles) &&
    spatial_temporal.category_hotspot_profiles.length > 0
      ? spatial_temporal.category_hotspot_profiles.map((c: any) => c.category)
      : Object.keys(eda?.categories?.top_10 || {});

  // Fetch prediction query history
  const fetchPredictionHistory = useCallback(
    (typeFilter: "all" | "ml_forecast" | "spatial_proximity" = historyTypeFilter) => {
      const qs = new URLSearchParams({ limit: "12" });
      if (typeFilter !== "all") {
        qs.set("prediction_type", typeFilter);
      }
      fetch(`${API_BASE_URL}/api/prediction-history?${qs.toString()}`)
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => {
          if (d?.history) {
            setPredHistory(d.history);
            setHistoryBackend(d.database_backend || "SQLite");
          }
        })
        .catch(() => {});
    },
    [historyTypeFilter]
  );

  useEffect(() => {
    let mounted = true;

    fetch(`${API_BASE_URL}/health`)
      .then((r) => {
        if (r.ok && mounted) {
          setBackendOnline(true);
          fetchPredictionHistory();
        }
      })
      .catch(() => {
        if (mounted) setBackendOnline(false);
      });

    fetch(`${API_BASE_URL}/health/ready`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (mounted && d?.status === "ready") {
          setMlServiceReady(true);
        }
      })
      .catch(() => {
        if (mounted) setMlServiceReady(false);
      });

    fetch(`${API_BASE_URL}/api/areas`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (mounted && Array.isArray(d?.areas) && d.areas.length > 0) {
          setAvailableAreas(d.areas.map((a: any) => a.community_area_id));
        }
      })
      .catch(() => {});

    fetch(`${API_BASE_URL}/api/model-info`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (mounted && d) setModelInfo(d);
      })
      .catch(() => {});

    Promise.allSettled([
      fetch(`${API_BASE_URL}/api/summary`).then((r) => (r.ok ? r.json() : Promise.reject(r.status))),
      fetch(`${API_BASE_URL}/api/hotspots`).then((r) => (r.ok ? r.json() : Promise.reject(r.status))),
      fetch(`${API_BASE_URL}/api/experiments`).then((r) => (r.ok ? r.json() : Promise.reject(r.status))),
      fetch(`${API_BASE_URL}/api/spatial-temporal`).then((r) => (r.ok ? r.json() : Promise.reject(r.status))),
      fetch(`${API_BASE_URL}/api/kde`).then((r) => (r.ok ? r.json() : Promise.reject(r.status))),
    ]).then(([sumRes, hotRes, expRes, stRes, kdeRes]) => {
      if (!mounted) return;
      let anyLive = false;
      const errors: string[] = [];

      if (sumRes.status === "fulfilled" && sumRes.value?.results_summary) {
        setSummary(sumRes.value);
        anyLive = true;
      } else {
        errors.push("/api/summary");
      }

      if (hotRes.status === "fulfilled" && Array.isArray(hotRes.value?.clusters)) {
        setClusters(hotRes.value.clusters);
        anyLive = true;
      } else {
        errors.push("/api/hotspots");
      }

      if (expRes.status === "fulfilled" && Array.isArray(expRes.value)) {
        setExperiments(expRes.value);
        anyLive = true;
      } else {
        errors.push("/api/experiments");
      }

      if (stRes.status === "fulfilled" && stRes.value?.hourly_distribution) {
        setSpatialTemporal(stRes.value);
        anyLive = true;
      } else {
        errors.push("/api/spatial-temporal");
      }

      if (kdeRes.status === "fulfilled" && kdeRes.value?.grid_size) {
        setKdeSurface(kdeRes.value);
        setKdeMeta({
          grid_size: kdeRes.value.grid_size,
          bandwidth_meters: kdeRes.value.bandwidth_meters,
          target_year: kdeRes.value.target_year,
        });
      }

      setAnalyticsDataSource(anyLive ? "live" : "fallback");
      setAnalyticsError(
        errors.length > 0 && anyLive
          ? `Partial live load (offline data used for: ${errors.join(", ")})`
          : errors.length > 0
          ? "Live data service is offline. Showing saved historical data."
          : null
      );
    });

    return () => {
      mounted = false;
    };
  }, [fetchPredictionHistory]);

  // Fetch ML cross-boundary hotspots for selected Community Area
  useEffect(() => {
    if (activeTab !== "map" || !mlServiceReady) return;
    let mounted = true;
    setLoadingMlHotspots(true);
    setMlMapError(null);

    fetch(`${API_BASE_URL}/api/hotspots/${mapAreaId}?limit=50`)
      .then(async (r) => {
        const d = await r.json().catch(() => null);
        if (!r.ok) {
          throw new Error(d?.detail || `Failed with status ${r.status}`);
        }
        return d;
      })
      .then((d) => {
        if (!mounted) return;
        setMlMapHotspots(Array.isArray(d?.clusters) ? d.clusters : []);
        setMlMapMeta({
          total_matching_clusters: d?.total_matching_clusters ?? 0,
          dominant_clusters_count: d?.dominant_clusters_count ?? 0,
          cross_boundary_clusters_count: d?.cross_boundary_clusters_count ?? 0,
        });
      })
      .catch((err: any) => {
        if (!mounted) return;
        setMlMapHotspots([]);
        setMlMapMeta(null);
        setMlMapError(err?.message || "Unable to load area hotspots.");
      })
      .finally(() => {
        if (mounted) setLoadingMlHotspots(false);
      });

    return () => {
      mounted = false;
    };
  }, [activeTab, mlServiceReady, mapAreaId]);

  // Fetch filtered incidents when map filters change
  useEffect(() => {
    if (activeTab !== "map" || !backendOnline) return;
    setLoadingMapIncidents(true);
    const qs = new URLSearchParams({ limit: "600" });
    if (clusterFilter !== null) qs.set("cluster_id", String(clusterFilter));
    if (categoryFilter) qs.set("category", categoryFilter);
    if (timeWindowFilter) qs.set("time_window", timeWindowFilter);

    fetch(`${API_BASE_URL}/api/historical-incidents?${qs.toString()}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.incidents) setMapIncidents(d.incidents);
      })
      .catch(() => setMapIncidents([]))
      .finally(() => setLoadingMapIncidents(false));
  }, [activeTab, backendOnline, clusterFilter, categoryFilter, timeWindowFilter]);

  const handleMlPredict = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsMlPredicting(true);
    setMlPredError(null);
    setMlPredResult(null);

    try {
      const res = await fetch(`${API_BASE_URL}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          community_area: mlAreaId,
          date: mlDate,
          include_hotspots: mlIncludeHotspots,
          hotspot_limit: 5,
        }),
      });

      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const detail =
          typeof data?.detail === "string"
            ? data.detail
            : Array.isArray(data?.detail)
            ? data.detail.map((item: any) => item.msg || JSON.stringify(item)).join("; ")
            : `Prediction request failed with status ${res.status}.`;
        setMlPredError(detail);
        return;
      }

      setMlPredResult(data);
      fetchPredictionHistory();
    } catch {
      setMlPredError(
        `Unable to reach the prediction service at ${API_BASE_URL}. Please ensure the backend service is running.`
      );
    } finally {
      setIsMlPredicting(false);
    }
  };

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsPredicting(true);

    try {
      const res = await fetch(`${API_BASE_URL}/api/predict-risk`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          latitude: predLat,
          longitude: predLon,
          date: predDate,
          time: predTime,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setPredResult(data);
        fetchPredictionHistory();
        setIsPredicting(false);
        return;
      }
    } catch {
      // Local calculation fallback
    }

    let nearestC = clusters[0];
    let minD = 999999;
    clusters.forEach((c: any) => {
      const dLat = ((c.centroid_latitude - predLat) * Math.PI) / 180;
      const dLon = ((c.centroid_longitude - predLon) * Math.PI) / 180;
      const a =
        Math.sin(dLat / 2) ** 2 +
        Math.cos((predLat * Math.PI) / 180) *
          Math.cos((c.centroid_latitude * Math.PI) / 180) *
          Math.sin(dLon / 2) ** 2;
      const dist = 6371.0088 * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
      if (dist < minD) {
        minD = dist;
        nearestC = c;
      }
    });

    let tier = "Lower Historical Concentration (More than 1.5 km from High-Crime Areas)";
    if (minD <= 0.5) tier = "High Historical Concentration (Within 500 Meters of a High-Crime Area)";
    else if (minD <= 1.5) tier = "Moderate Proximity (0.5 km to 1.5 km from a High-Crime Area)";

    setPredResult({
      status: "HISTORICAL_PROXIMITY_CHECK",
      query_coordinates: { latitude: predLat, longitude: predLon },
      nearest_hotspot: nearestC,
      distance_to_hotspot_km: parseFloat(minD.toFixed(3)),
      provisional_spatial_risk_tier: tier,
      model_integration_status: "OFFLINE_SPATIAL_FALLBACK",
      disclaimer:
        "Notice: This result measures how close this location is to past high-crime areas in Chicago. It reflects historical crime reports and does not guarantee future safety or predict individual events.",
    });
    setIsPredicting(false);
  };

  const navItems = [
    { id: "dashboard", label: "Crime Intelligence Dashboard" },
    { id: "map", label: "Explore Crime Map" },
    { id: "hotspots", label: "High-Crime Area Analysis" },
    { id: "analytics", label: "Crime Trends Over Time" },
    { id: "prediction", label: "Area Risk Assessment" },
    { id: "methodology", label: "How It Works and Ethics" },
    { id: "governance", label: "Terms and Privacy Policy" },
  ];

  const filteredClusters = clusters.filter((c: any) => {
    if (!clusterSearchQuery) return true;
    const q = clusterSearchQuery.toLowerCase();
    return (
      c.cluster_id.toString().includes(q) ||
      c.primary_crime_type.toLowerCase().includes(q) ||
      c.dominant_community_area.toString().includes(q)
    );
  });

  return (
    <div
      className="flex h-screen w-screen overflow-hidden bg-[#EFECE6] text-[#111111]"
      style={{ fontFamily: "'Helvetica Neue', Helvetica, Arial, sans-serif" }}
    >
      {/* ─── SIDEBAR ──────────────────────────────────────────── */}
      <aside className="w-64 flex-shrink-0 flex flex-col justify-between p-6 bg-[#E8E4DA] border-r border-[#D6D1C7] z-20">
        <div>
          <div className="pb-5 mb-5 border-b border-[#D6D1C7]">
            <h1 className="font-black text-sm tracking-tight text-[#111111] uppercase">
              Urban Crime AI
            </h1>
            <p className="text-[11px] text-[#555555] font-bold uppercase tracking-wider mt-0.5">
              Public Crime Insights
            </p>
          </div>

          <nav className="space-y-1">
            {navItems.map(({ id, label }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  onClick={() => setActiveTab(id as any)}
                  className={`w-full text-left px-3 py-2.5 text-xs font-bold uppercase tracking-wider rounded-none ${
                    active
                      ? "bg-[#111111] text-[#EFECE6]"
                      : "text-[#444444]"
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="pt-4 border-t border-[#D6D1C7] text-xs space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[#666666] font-bold uppercase text-[10px]">Data Service</span>
            <span className="font-mono font-bold text-[11px] text-[#111111]">
              {backendOnline ? "CONNECTED" : "OFFLINE MODE"}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[#666666] font-bold uppercase text-[10px]">Forecast Model</span>
            <span className="font-mono font-bold text-[11px] text-[#111111]">
              {mlServiceReady ? "READY" : "STANDBY"}
            </span>
          </div>
        </div>
      </aside>

      {/* ─── MAIN CONTENT VIEWPORT ───────────────────────────── */}
      <main className="flex-1 flex flex-col h-full overflow-hidden bg-[#EFECE6]">
        <header className="h-14 flex-shrink-0 px-8 flex items-center justify-between border-b border-[#D6D1C7] bg-[#E8E4DA] z-10">
          <div className="flex items-center gap-4">
            <h2 className="text-xs font-black uppercase tracking-wider text-[#111111]">
              {activeTab === "dashboard" && "Crime Intelligence Dashboard"}
              {activeTab === "map" && "Explore Crime Map"}
              {activeTab === "hotspots" && "High-Crime Area Analysis"}
              {activeTab === "analytics" && "Crime Trends Over Time"}
              {activeTab === "prediction" && "Area Risk Assessment"}
              {activeTab === "methodology" && "How It Works and Ethics"}
              {activeTab === "governance" && "Terms of Service and Privacy Policy"}
            </h2>
            <span className="text-[11px] font-bold uppercase text-[#666666] border-l border-[#D6D1C7] pl-3">
              City of Chicago (2020-2025)
            </span>
          </div>

          <div className="flex items-center gap-4 text-xs font-bold font-mono">
            <span className="px-2.5 py-1 bg-[#DDD8CE] border border-[#C8C2B4] text-[#111111]">
              {kpis.total_records_analyzed.toLocaleString()} Crime Reports
            </span>
            <span className="px-2.5 py-1 bg-[#111111] text-[#EFECE6]">
              {kpis.num_clusters_identified} High-Crime Areas
            </span>
          </div>
        </header>

        <div className="flex-1 overflow-y-auto p-8">
          {/* ════════════════ TAB 1: DASHBOARD ════════════════ */}
          {activeTab === "dashboard" && (
            <div className="max-w-6xl mx-auto space-y-8 pb-12">
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
                <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7]">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-[#666666] block">
                    Total Crime Incidents
                  </span>
                  <div className="text-2xl font-black font-mono text-[#111111] mt-1">
                    {kpis.total_records_analyzed.toLocaleString()}
                  </div>
                  <p className="text-[11px] text-[#444444] font-medium mt-1">
                    {analyticsDataSource === "live"
                      ? "Connected to live city data"
                      : analyticsDataSource === "loading"
                      ? "Syncing data..."
                      : "Saved historical dataset"}
                  </p>
                </div>

                <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7]">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-[#666666] block">
                    High-Crime Areas
                  </span>
                  <div className="text-2xl font-black font-mono text-[#111111] mt-1">
                    {kpis.num_clusters_identified}
                  </div>
                  <p className="text-[11px] text-[#444444] font-medium mt-1">
                    Areas with {params.min_samples}+ crimes within {params.eps_meters}m
                  </p>
                </div>

                <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7]">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-[#666666] block">
                    Crimes in High-Crime Areas
                  </span>
                  <div className="text-2xl font-black font-mono text-[#111111] mt-1">
                    {kpis.clustered_percentage}%
                  </div>
                  <p className="text-[11px] text-[#444444] font-medium mt-1">
                    {kpis.clustered_incidents.toLocaleString()} reports inside these areas
                  </p>
                </div>

                <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7]">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-[#666666] block">
                    Crimes Outside High-Crime Areas
                  </span>
                  <div className="text-2xl font-black font-mono text-[#111111] mt-1">
                    {kpis.noise_percentage}%
                  </div>
                  <p className="text-[11px] text-[#444444] font-medium mt-1">
                    {kpis.noise_incidents.toLocaleString()} spread-out reports across Chicago
                  </p>
                </div>
              </div>

              <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] space-y-4">
                <div className="flex items-center justify-between pb-3 border-b border-[#D6D1C7]">
                  <div>
                    <h3 className="text-sm font-bold uppercase tracking-wider text-[#111111]">
                      Where High-Crime Areas Are Located in Chicago
                    </h3>
                    <p className="text-xs text-[#555555] mt-0.5">
                      Map of neighborhoods where past crime reports are most concentrated (2020-2025 historical data).
                    </p>
                  </div>

                  <button
                    onClick={() => setActiveTab("map")}
                    className="px-4 py-2 bg-[#111111] text-[#EFECE6] text-xs font-bold uppercase tracking-wider rounded-none"
                  >
                    Open Full Map [-&gt;]
                  </button>
                </div>

                <div className="h-[480px] w-full border border-[#D6D1C7]">
                  <CrimeMap
                    clusters={clusters}
                    filterClusterId={clusterFilter}
                    onSelectCluster={setSelectedCluster}
                  />
                </div>

                <div className="flex items-center justify-between text-xs text-[#555555] pt-1">
                  <span>Use the Dark/Light Map toggle in the top-right corner of the map to change views.</span>
                  <span className="font-mono font-bold text-[#111111]">
                    {clusterEnvelope
                      ? `Coverage: ${clusterEnvelope.minLat.toFixed(2)} deg N to ${clusterEnvelope.maxLat.toFixed(2)} deg N`
                      : "Coverage: City of Chicago (2020-2025)"}
                  </span>
                </div>
                {analyticsError && (
                  <p className="text-[11px] text-[#B45309] font-medium">{analyticsError}</p>
                )}
              </div>

              <details className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] text-xs text-[#333333] leading-relaxed">
                <summary className="font-bold uppercase tracking-wider text-[#111111] cursor-pointer">
                  About This Analysis &amp; View Technical Details
                </summary>
                <div className="mt-4 pt-4 border-t border-[#D6D1C7] space-y-3">
                  <p>
                    <strong>Historical Analysis vs. Future Prediction:</strong> This dashboard summarizes where past
                    crime reports were concentrated between 2020 and 2025. Being outside a high-crime area does not mean
                    a neighborhood is completely safe. For area-level daily risk estimates, use the Area Risk Assessment
                    tab.
                  </p>
                  <p>
                    <strong>How Clustering &amp; Forecasting Work:</strong> High-crime groups are identified using DBSCAN
                    with a spherical Haversine distance metric (Earth radius R = 6,371.0088 km), neighborhood radius
                    epsilon = {params.eps_meters} meters, and minimum samples = {params.min_samples} incidents. The
                    integrated forecasting model also uses a Random Forest Regressor trained on 34 spatial, temporal, lag,
                    and weather features.
                  </p>
                </div>
              </details>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div
                  onClick={() => setActiveTab("hotspots")}
                  className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] cursor-pointer"
                >
                  <span className="text-xs font-bold uppercase text-[#666666]">01 / AREA LIST</span>
                  <h4 className="font-black text-sm uppercase text-[#111111] mt-1">
                    Browse High-Crime Areas
                  </h4>
                  <p className="text-xs text-[#444444] mt-1">
                    View all {clusters.length} identified crime groups, their most common offenses, and how the distance settings were tested.
                  </p>
                </div>

                <div
                  onClick={() => setActiveTab("prediction")}
                  className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] cursor-pointer"
                >
                  <span className="text-xs font-bold uppercase text-[#666666]">02 / AREA &amp; LOCATION CHECK</span>
                  <h4 className="font-black text-sm uppercase text-[#111111] mt-1">
                    Area Risk Assessment
                  </h4>
                  <p className="text-xs text-[#444444] mt-1">
                    Run a daily crime-count forecast for any Chicago Community Area or check how close any location is to past high-crime areas.
                  </p>
                </div>
              </div>
            </div>
          )}

          {/* ════════════════ TAB 2: CRIME MAP ════════════════ */}
          {activeTab === "map" && (
            <div className="max-w-6xl mx-auto space-y-4 h-full flex flex-col pb-8">
              <div className="p-4 bg-[#E8E4DA] border border-[#D6D1C7] space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <h3 className="text-xs font-bold uppercase tracking-wider text-[#111111]">
                      Filter Crime Map
                    </h3>
                    <p className="text-[11px] text-[#555555]">
                      Narrow down the map by crime type, time of day, or a specific high-crime group
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <select
                      value={categoryFilter}
                      onChange={(e) => setCategoryFilter(e.target.value)}
                      className="p-2 bg-[#EFECE6] border border-[#C8C2B4] text-xs font-bold uppercase rounded-none focus:outline-none"
                    >
                      <option value="">All Crime Types</option>
                      {mapCategories.map((cat: string) => (
                        <option key={cat} value={cat}>
                          {cat}
                        </option>
                      ))}
                    </select>

                    <select
                      value={timeWindowFilter}
                      onChange={(e) => setTimeWindowFilter(e.target.value)}
                      className="p-2 bg-[#EFECE6] border border-[#C8C2B4] text-xs font-bold uppercase rounded-none focus:outline-none"
                    >
                      <option value="">All Times of Day</option>
                      <option value="Morning">Morning (06:00-11:59)</option>
                      <option value="Afternoon">Afternoon (12:00-17:59)</option>
                      <option value="Evening">Evening (18:00-23:59)</option>
                      <option value="Night">Night (00:00-05:59)</option>
                    </select>

                    <select
                      value={clusterFilter ?? ""}
                      onChange={(e) =>
                        setClusterFilter(
                          e.target.value === "" ? null : parseInt(e.target.value)
                        )
                      }
                      className="p-2 bg-[#EFECE6] border border-[#C8C2B4] text-xs font-bold uppercase rounded-none focus:outline-none"
                    >
                      <option value="">All {clusters.length} High-Crime Areas</option>
                      {clusters.map((c: any) => (
                        <option key={c.cluster_id} value={c.cluster_id}>
                          Group #{c.cluster_id} (Community Area {c.dominant_community_area})
                        </option>
                      ))}
                    </select>

                    {(clusterFilter !== null || categoryFilter || timeWindowFilter) && (
                      <button
                        onClick={() => {
                          setClusterFilter(null);
                          setCategoryFilter("");
                          setTimeWindowFilter("");
                        }}
                        className="px-3 py-2 bg-[#DDD8CE] text-xs font-bold uppercase border border-[#C8C2B4] rounded-none"
                      >
                        Reset
                      </button>
                    )}

                    {loadingMapIncidents && (
                      <span className="text-xs font-mono font-bold text-[#B45309]">
                        Loading reports...
                      </span>
                    )}
                  </div>
                </div>

                {/* Layer Toggles & Area Selector for Local ML Hotspots & Density Grid */}
                <div className="pt-3 border-t border-[#D6D1C7] flex flex-wrap items-center justify-between gap-3 text-xs">
                  <div className="flex flex-wrap items-center gap-4">
                    <span className="font-bold uppercase text-[#444444]">Map Layers:</span>
                    <label className="flex items-center gap-1.5 cursor-pointer text-[#111111] font-medium">
                      <input
                        type="checkbox"
                        checked={showIncidentsLayer}
                        onChange={(e) => setShowIncidentsLayer(e.target.checked)}
                      />
                      Crime Reports
                    </label>
                    <label className="flex items-center gap-1.5 cursor-pointer text-[#111111] font-medium">
                      <input
                        type="checkbox"
                        checked={showSpatialClustersLayer}
                        onChange={(e) => setShowSpatialClustersLayer(e.target.checked)}
                      />
                      29 Citywide Crime Groups (500m)
                    </label>
                    <label className="flex items-center gap-1.5 cursor-pointer text-[#111111] font-medium">
                      <input
                        type="checkbox"
                        checked={showMlHotspotsLayer}
                        onChange={(e) => setShowMlHotspotsLayer(e.target.checked)}
                      />
                      Local Area Hotspots (100m)
                    </label>
                    <label className="flex items-center gap-1.5 cursor-pointer text-[#111111] font-medium">
                      <input
                        type="checkbox"
                        checked={showKdeLayer}
                        onChange={(e) => setShowKdeLayer(e.target.checked)}
                      />
                      Area Density Grid {kdeMeta ? `(${kdeMeta.grid_size}x${kdeMeta.grid_size})` : ""}
                    </label>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-bold uppercase text-[#444444]">Neighborhood Area:</span>
                    <select
                      value={mapAreaId}
                      onChange={(e) => setMapAreaId(parseInt(e.target.value, 10))}
                      className="p-1.5 bg-[#EFECE6] border border-[#C8C2B4] text-xs font-mono font-bold rounded-none focus:outline-none"
                    >
                      {availableAreas.map((a) => (
                        <option key={a} value={a}>
                          Area {a}
                        </option>
                      ))}
                    </select>
                    {loadingMlHotspots && (
                      <span className="font-mono text-[#B45309] font-bold">Loading hotspots...</span>
                    )}
                    {!loadingMlHotspots && mlMapMeta && (
                      <span className="px-2 py-1 bg-[#DDD8CE] border border-[#C8C2B4] font-mono text-[11px] font-bold">
                        Area {mapAreaId}: {mlMapMeta.total_matching_clusters} hotspots ({mlMapMeta.cross_boundary_clusters_count} cross-boundary)
                      </span>
                    )}
                    {mlMapError && (
                      <span className="text-[#B91C1C] font-medium">{mlMapError}</span>
                    )}
                  </div>
                </div>
              </div>

              <div className="p-2 bg-[#E8E4DA] border border-[#D6D1C7] flex-1 min-h-[580px]">
                <CrimeMap
                  clusters={clusters}
                  mlClusters={mlMapHotspots}
                  kdeSurface={kdeSurface}
                  incidents={mapIncidents}
                  showIncidents={showIncidentsLayer}
                  showSpatialClusters={showSpatialClustersLayer}
                  showMlHotspots={showMlHotspotsLayer}
                  showKdeSurface={showKdeLayer}
                  selectedAreaId={mapAreaId}
                  filterClusterId={clusterFilter}
                  onSelectCluster={setSelectedCluster}
                />
              </div>

              {selectedCluster && (
                <div className="p-4 bg-[#E8E4DA] border border-[#111111] flex items-center justify-between">
                  <div className="space-y-1">
                    <span className="font-bold text-xs uppercase text-[#111111]">
                      High-Crime Group #{selectedCluster.cluster_id} Selected (Neighborhood Area {selectedCluster.dominant_community_area})
                    </span>
                    <p className="text-xs text-[#444444]">
                      Center Point: {selectedCluster.centroid_latitude.toFixed(4)} deg N, {selectedCluster.centroid_longitude.toFixed(4)} deg W | Total Crimes: {selectedCluster.incident_count.toLocaleString()} | Most Common Crime: {selectedCluster.primary_crime_type}
                    </p>
                  </div>
                  <button
                    onClick={() => setSelectedCluster(null)}
                    className="px-3 py-1 bg-[#111111] text-[#EFECE6] text-xs font-bold uppercase rounded-none"
                  >
                    Close
                  </button>
                </div>
              )}

              <details className="p-4 bg-[#E8E4DA] border border-[#D6D1C7] text-xs text-[#333333] leading-relaxed">
                <summary className="font-bold uppercase tracking-wider text-[#111111] cursor-pointer">
                  How Does This Work?
                </summary>
                <div className="mt-3 pt-3 border-t border-[#D6D1C7] space-y-2">
                  <p>
                    The map lets you view four layers together: individual crime reports, 29 citywide high-crime groups
                    (500m search radius), fine-grained local hotspots (100m search radius across 617 clusters) for any
                    selected Community Area, and a citywide Kernel Density Estimation (KDE) grid.
                  </p>
                  <p>
                    <strong>Technical Note:</strong> Citywide groups use DBSCAN with spherical Haversine distance
                    (epsilon = 500m, min_samples = 50), while fine-grained local hotspots use epsilon = 100m. Points
                    marked outside groups represent dispersed reports that do not form a dense cluster.
                  </p>
                </div>
              </details>
            </div>
          )}

          {/* ════════════════ TAB 3: HOTSPOT ANALYSIS ════════════════ */}
          {activeTab === "hotspots" && (
            <div className="max-w-6xl mx-auto space-y-6 pb-12">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#D6D1C7] pb-4">
                <div className="flex gap-2">
                  <button
                    onClick={() => setHotspotSubTab("clusters")}
                    className={`px-4 py-2 text-xs font-bold uppercase tracking-wider rounded-none ${
                      hotspotSubTab === "clusters"
                        ? "bg-[#111111] text-[#EFECE6]"
                        : "bg-[#E8E4DA] text-[#444444] border border-[#C8C2B4]"
                    }`}
                  >
                    Identified Crime Groups ({clusters.length})
                  </button>
                  <button
                    onClick={() => setHotspotSubTab("experiments")}
                    className={`px-4 py-2 text-xs font-bold uppercase tracking-wider rounded-none ${
                      hotspotSubTab === "experiments"
                        ? "bg-[#111111] text-[#EFECE6]"
                        : "bg-[#E8E4DA] text-[#444444] border border-[#C8C2B4]"
                    }`}
                  >
                    Sensitivity Tests ({experiments.length})
                  </button>
                  <button
                    onClick={() => setHotspotSubTab("params")}
                    className={`px-4 py-2 text-xs font-bold uppercase tracking-wider rounded-none ${
                      hotspotSubTab === "params"
                        ? "bg-[#111111] text-[#EFECE6]"
                        : "bg-[#E8E4DA] text-[#444444] border border-[#C8C2B4]"
                    }`}
                  >
                    How Grouping Works
                  </button>
                </div>

                {hotspotSubTab === "clusters" && (
                  <div className="w-64">
                    <input
                      type="text"
                      placeholder="Search by group #, crime, area..."
                      value={clusterSearchQuery}
                      onChange={(e) => setClusterSearchQuery(e.target.value)}
                      className="p-2 bg-[#E8E4DA] border border-[#C8C2B4] text-xs font-bold text-[#111111] w-full rounded-none focus:outline-none"
                    />
                  </div>
                )}
              </div>

              {hotspotSubTab === "clusters" && (
                <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] space-y-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-xs font-bold uppercase text-[#111111]">
                        Identified Crime Groups ({filteredClusters.length})
                      </h3>
                      <p className="text-[11px] text-[#555555]">
                        Shows the most common crime type, center location, and past crime count for each area
                      </p>
                    </div>
                    <span className="text-xs font-mono font-bold text-[#111111]">
                      Rule: {params.min_samples}+ crimes within {params.eps_meters}m
                    </span>
                  </div>

                  <div className="overflow-x-auto border border-[#D6D1C7]">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead>
                        <tr className="bg-[#DDD8CE] border-b border-[#D6D1C7] font-bold uppercase text-[#444444]">
                          <th className="p-3">Group ID</th>
                          <th className="p-3">Total Crimes</th>
                          <th className="p-3">Share of All Crimes</th>
                          <th className="p-3">Center Location (Lat, Lon)</th>
                          <th className="p-3">Most Common Crime</th>
                          <th className="p-3">Neighborhood Area</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#D6D1C7] font-mono">
                        {filteredClusters.map((c: any) => (
                          <tr key={c.cluster_id}>
                            <td className="p-3 font-bold text-[#111111]">#{c.cluster_id}</td>
                            <td className="p-3">{c.incident_count.toLocaleString()}</td>
                            <td className="p-3">{c.percentage_of_total}%</td>
                            <td className="p-3">
                              {c.centroid_latitude.toFixed(4)} deg N, {c.centroid_longitude.toFixed(4)} deg W
                            </td>
                            <td className="p-3 font-sans font-bold text-[#111111]">{c.primary_crime_type}</td>
                            <td className="p-3 font-sans text-[#444444]">Area #{c.dominant_community_area}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <details className="p-4 bg-[#EFECE6] border border-[#D6D1C7] text-xs text-[#333333] leading-relaxed">
                    <summary className="font-bold uppercase tracking-wider text-[#111111] cursor-pointer">
                      View Technical Details
                    </summary>
                    <p className="mt-2 pt-2 border-t border-[#D6D1C7]">
                      These {clusters.length} groups are DBSCAN clusters computed with epsilon = {params.eps_meters}m
                      and min_samples = {params.min_samples} using spherical Haversine distance. Each group&apos;s
                      center is the mean latitude and longitude of its member incidents.
                    </p>
                  </details>
                </div>
              )}

              {hotspotSubTab === "experiments" && (
                <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] space-y-4">
                  <div>
                    <h3 className="text-xs font-bold uppercase text-[#111111]">
                      How Different Distance and Count Settings Compare ({experiments.length} Tests)
                    </h3>
                    <p className="text-[11px] text-[#555555]">
                      We tested different search distances (200m to 1000m) and minimum crime counts (15 to 100) to find the clearest grouping
                    </p>
                  </div>

                  <div className="overflow-x-auto border border-[#D6D1C7]">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead>
                        <tr className="bg-[#DDD8CE] border-b border-[#D6D1C7] font-bold uppercase text-[#444444]">
                          <th className="p-3">Search Radius (Epsilon)</th>
                          <th className="p-3">Minimum Crimes Required</th>
                          <th className="p-3">Crime Groups Found</th>
                          <th className="p-3">Crimes in Groups</th>
                          <th className="p-3">% Outside Groups</th>
                          <th className="p-3">Status</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#D6D1C7] font-mono">
                        {experiments.slice(0, 15).map((exp: any, idx: number) => {
                          const isSelected = exp.epsilon_km === 0.5 && exp.min_samples === 50;
                          return (
                            <tr
                              key={idx}
                              className={isSelected ? "bg-[#111111] text-[#EFECE6]" : ""}
                            >
                              <td className="p-3 font-bold">{exp.epsilon_km} km ({exp.epsilon_km * 1000}m)</td>
                              <td className="p-3">{exp.min_samples}</td>
                              <td className="p-3">{exp.n_clusters}</td>
                              <td className="p-3">{exp.clustered_incidents.toLocaleString()}</td>
                              <td className="p-3">{exp.noise_percentage}%</td>
                              <td className="p-3 font-sans font-bold uppercase">
                                {isSelected ? "CHOSEN SETTING" : "TESTED"}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {hotspotSubTab === "params" && (
                <div className="p-6 bg-[#E8E4DA] border border-[#D6D1C7] space-y-6 text-xs text-[#333333] leading-relaxed">
                  <div>
                    <h3 className="text-xs font-bold uppercase tracking-wider text-[#111111]">
                      How High-Crime Areas Are Grouped
                    </h3>
                    <p className="mt-2">
                      Instead of forcing neighborhoods into equal-sized circles, our system looks for places where many
                      crime reports happen close together along real city streets, transit stops, and commercial blocks.
                      Isolated reports that are far from any dense group are kept separate so they do not distort the map.
                    </p>
                  </div>

                  <details className="p-4 bg-[#EFECE6] border border-[#D6D1C7] space-y-4">
                    <summary className="font-bold uppercase tracking-wider text-[#111111] cursor-pointer">
                      View Technical Details (DBSCAN &amp; Parameter Selection)
                    </summary>
                    <div className="pt-3 border-t border-[#D6D1C7] space-y-4">
                      <div className="space-y-1">
                        <h4 className="font-bold uppercase text-[#111111]">
                          1. Why DBSCAN over K-Means
                        </h4>
                        <p>
                          K-means assumes convex, spherical clusters of equal size. Urban crime follows irregular linear
                          street networks, transit arteries, and commercial strips. DBSCAN discovers arbitrary non-convex
                          geometric shapes and explicitly designates low-density incidents as unclustered background noise (-1).
                        </p>
                      </div>

                      <div className="space-y-1 pt-3 border-t border-[#D6D1C7]">
                        <h4 className="font-bold uppercase text-[#111111]">
                          2. Parameter Selection Criteria
                        </h4>
                        <p>
                          At epsilon = 200m, spatial fragmentation occurred, discarding up to 92.8% of incidents as noise.
                          At epsilon &gt;= 750m, spatial chaining collapsed Chicago into 5 mega-clusters (&gt;94% in a single cluster).
                          The selected configuration of epsilon = 500m and min_samples = 50 isolates 29 distinct, interpretable
                          crime corridors while preserving 22.47% as baseline dispersed events.
                        </p>
                      </div>
                    </div>
                  </details>
                </div>
              )}
            </div>
          )}

          {/* ════════════════ TAB 4: ANALYTICS & TRENDS ════════════════ */}
          {activeTab === "analytics" && (
            <div className="max-w-6xl mx-auto space-y-6 pb-12">
              <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7]">
                <h3 className="text-xs font-bold uppercase text-[#111111]">
                  When and Where Crimes Happen Most
                </h3>
                <p className="text-[11px] text-[#555555] mt-0.5">
                  Explore how past crime reports vary by hour of day, daytime vs. nighttime, and crime type (2020-2025)
                </p>
              </div>

              {spatial_temporal && (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] space-y-3">
                    <h3 className="text-xs font-bold uppercase text-[#111111]">
                      Crimes by Hour of Day (24-Hour Pattern)
                    </h3>
                    <div className="h-[260px] w-full pt-2">
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={spatial_temporal.hourly_distribution}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#D6D1C7" />
                          <XAxis dataKey="label" stroke="#444444" fontSize={10} interval={3} />
                          <YAxis stroke="#444444" fontSize={10} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#EFECE6",
                              borderColor: "#111111",
                              borderRadius: "0px",
                              fontSize: "11px",
                              color: "#111111",
                            }}
                          />
                          <Area
                            type="monotone"
                            dataKey="count"
                            name="Crime Reports"
                            stroke="#111111"
                            fill="#C8C2B4"
                            fillOpacity={0.6}
                          />
                        </AreaChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] space-y-3">
                    <h3 className="text-xs font-bold uppercase text-[#111111]">
                      Daytime vs. Nighttime Crimes in Top Areas
                    </h3>
                    <div className="h-[260px] w-full pt-2">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={spatial_temporal.cluster_day_night_shifts.slice(0, 8)}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#D6D1C7" />
                          <XAxis dataKey="cluster_label" stroke="#444444" fontSize={10} />
                          <YAxis stroke="#444444" fontSize={10} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#EFECE6",
                              borderColor: "#111111",
                              borderRadius: "0px",
                              fontSize: "11px",
                              color: "#111111",
                            }}
                          />
                          <Legend wrapperStyle={{ fontSize: "11px" }} />
                          <Bar dataKey="daytime_count" name="Daytime" fill="#444444" />
                          <Bar dataKey="nighttime_count" name="Nighttime" fill="#111111" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] space-y-3">
                    <h3 className="text-xs font-bold uppercase text-[#111111]">
                      Crimes by 6-Hour Time Period
                    </h3>
                    <div className="h-[250px] w-full pt-2">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={spatial_temporal.time_windows}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#D6D1C7" />
                          <XAxis dataKey="window" stroke="#444444" fontSize={10} />
                          <YAxis stroke="#444444" fontSize={10} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#EFECE6",
                              borderColor: "#111111",
                              borderRadius: "0px",
                              fontSize: "11px",
                              color: "#111111",
                            }}
                          />
                          <Bar dataKey="count" name="Crime Reports" fill="#222222" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] space-y-3">
                    <h3 className="text-xs font-bold uppercase text-[#111111]">
                      Which Crime Types Happen Most in High-Crime Areas
                    </h3>
                    <div className="h-[250px] w-full pt-2">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={spatial_temporal.category_hotspot_profiles.slice(0, 7)}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#D6D1C7" />
                          <XAxis dataKey="category" stroke="#444444" fontSize={9} />
                          <YAxis stroke="#444444" fontSize={10} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#EFECE6",
                              borderColor: "#111111",
                              borderRadius: "0px",
                              fontSize: "11px",
                              color: "#111111",
                            }}
                          />
                          <Legend wrapperStyle={{ fontSize: "11px" }} />
                          <Bar dataKey="clustered" stackId="a" name="In High-Crime Areas" fill="#111111" />
                          <Bar dataKey="noise" stackId="a" name="Outside High-Crime Areas" fill="#888888" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>
              )}

              <details className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] text-xs text-[#333333] leading-relaxed">
                <summary className="font-bold uppercase tracking-wider text-[#111111] cursor-pointer">
                  About This Analysis
                </summary>
                <p className="mt-3 pt-3 border-t border-[#D6D1C7]">
                  These charts summarize historical Chicago crime reports from 2020 to 2025 grouped by hour of day,
                  day/night shift, and offense category. They show past patterns to help communities and public
                  agencies understand when demand for services is highest, rather than predicting individual future crimes.
                </p>
              </details>
            </div>
          )}

          {/* ════════════════ TAB 5: AREA RISK ASSESSMENT ════════════════ */}
          {activeTab === "prediction" && (
            <div className="max-w-4xl mx-auto space-y-6 pb-12">
              {/* Service Readiness Banner */}
              <div className="p-4 bg-[#E8E4DA] border border-[#111111] text-xs space-y-1">
                <h4 className="font-bold uppercase text-[#111111]">
                  {mlServiceReady
                    ? "Live Crime Risk Forecast & Location Check Ready"
                    : "Forecast Service Offline (Location Proximity Check Still Available)"}
                </h4>
                <p className="text-[#444444] leading-relaxed">
                  {mlServiceReady ? (
                    <>
                      Connected to{" "}
                      <strong>{modelInfo?.model_name || "Random Forest Regressor"}</strong> (
                      {modelInfo?.feature_count || 34} features) trained on records from{" "}
                      <span className="font-mono">
                        {modelInfo?.historical_data_range?.start_date || "2020-01-31"}
                      </span>{" "}
                      to{" "}
                      <span className="font-mono">
                        {modelInfo?.historical_data_range?.end_date || "2025-12-31"}
                      </span>
                      . Important: These outputs estimate area-level trends and historical proximity, and never
                      guarantee that an area is completely safe.
                    </>
                  ) : (
                    <>
                      The live forecasting service at <span className="font-mono">{API_BASE_URL}</span> is currently
                      offline. You can still use the location proximity check below using saved city data.
                    </>
                  )}
                </p>
              </div>

              {/* SECTION A: COMMUNITY AREA CRIME FORECAST (POST /api/predict) */}
              <div className="p-6 bg-[#E8E4DA] border border-[#D6D1C7] space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-xs font-bold uppercase text-[#111111]">
                      1. Community Area Daily Crime Forecast
                    </h3>
                    <p className="text-[11px] text-[#555555] mt-0.5">
                      Estimate expected crime count and risk level for any of Chicago&apos;s 77 Community Areas
                    </p>
                  </div>
                  <span className="px-2.5 py-1 bg-[#DDD8CE] border border-[#C8C2B4] font-mono text-[11px] font-bold">
                    Scale: Low / Moderate / High / Very High
                  </span>
                </div>

                <div className="space-y-2">
                  <span className="text-[10px] font-bold text-[#666666] uppercase tracking-wider block">
                    Sample Community Areas:
                  </span>
                  <div className="flex flex-wrap gap-2">
                    {[
                      { label: "Area 8 (Near North)", id: 8 },
                      { label: "Area 32 (The Loop)", id: 32 },
                      { label: "Area 25 (Austin)", id: 25 },
                      { label: "Area 43 (South Shore)", id: 43 },
                      { label: "Area 9 (Edison Park)", id: 9 },
                    ].map((b) => (
                      <button
                        key={b.id}
                        type="button"
                        onClick={() => setMlAreaId(b.id)}
                        className={`px-3 py-1.5 text-xs font-bold uppercase rounded-none border ${
                          mlAreaId === b.id
                            ? "bg-[#111111] text-[#EFECE6] border-[#111111]"
                            : "bg-[#EFECE6] text-[#111111] border-[#C8C2B4]"
                        }`}
                      >
                        {b.label}
                      </button>
                    ))}
                  </div>
                </div>

                <form onSubmit={handleMlPredict} className="space-y-4 pt-1">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-bold uppercase text-[#444444] mb-1">
                        Community Area (1-77)
                      </label>
                      <select
                        value={mlAreaId}
                        onChange={(e) => setMlAreaId(parseInt(e.target.value, 10))}
                        className="p-2 bg-[#EFECE6] border border-[#C8C2B4] w-full font-mono text-xs font-bold text-[#111111] rounded-none focus:outline-none"
                      >
                        {availableAreas.map((areaNum) => (
                          <option key={areaNum} value={areaNum}>
                            Community Area {areaNum}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-xs font-bold uppercase text-[#444444] mb-1">
                        Date (2020-01-31 to 2025-12-31)
                      </label>
                      <input
                        type="date"
                        value={mlDate}
                        onChange={(e) => setMlDate(e.target.value)}
                        className="p-2 bg-[#EFECE6] border border-[#C8C2B4] w-full font-mono text-xs font-bold text-[#111111] rounded-none focus:outline-none"
                        required
                      />
                    </div>
                  </div>

                  <label className="flex items-center gap-2 text-xs text-[#333333] font-medium cursor-pointer">
                    <input
                      type="checkbox"
                      checked={mlIncludeHotspots}
                      onChange={(e) => setMlIncludeHotspots(e.target.checked)}
                    />
                    Include local high-crime spots inside this Community Area
                  </label>

                  <button
                    type="submit"
                    disabled={isMlPredicting}
                    className="w-full py-3 px-4 bg-[#111111] text-[#EFECE6] font-bold text-xs uppercase tracking-wider rounded-none"
                  >
                    {isMlPredicting ? "Running Forecast..." : "Check Area Risk Forecast [-&gt;]"}
                  </button>
                </form>

                {mlPredError && (
                  <div className="p-4 bg-[#EFECE6] border border-[#B91C1C] text-xs space-y-1">
                    <h4 className="font-bold uppercase text-[#B91C1C]">Forecast Error</h4>
                    <p className="text-[#333333]">{mlPredError}</p>
                  </div>
                )}

                {mlPredResult && (
                  <div className="p-5 bg-[#181818] text-[#EFECE6] border border-[#333333] space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#333333]">
                      <div>
                        <h4 className="font-bold text-xs uppercase text-[#EFECE6]">
                          Community Area {mlPredResult.query.community_area} | {mlPredResult.query.date}
                        </h4>
                        <span className="text-[11px] text-[#AAAAAA]">
                          {mlPredResult.model_info?.model_name} (
                          {mlPredResult.query.is_historical
                            ? "Historical Data Evaluation"
                            : "30-Day Rolling Forecast"}
                          )
                        </span>
                      </div>
                      <span className="px-3 py-1 bg-[#262626] border border-[#555555] text-xs font-bold uppercase">
                        Estimated Risk: {mlPredResult.prediction.risk_tier}
                      </span>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                      <div className="p-3 bg-[#262626] border border-[#333333] space-y-1">
                        <span className="text-[10px] uppercase font-bold text-[#888888]">
                          Forecasted Crime Count
                        </span>
                        <div className="font-black font-mono text-base text-[#EFECE6]">
                          {mlPredResult.prediction.predicted_crime_count.toFixed(2)} reports
                        </div>
                      </div>

                      <div className="p-3 bg-[#262626] border border-[#333333] space-y-1">
                        <span className="text-[10px] uppercase font-bold text-[#888888]">
                          Recorded Actual Count
                        </span>
                        <div className="font-black font-mono text-base text-[#EFECE6]">
                          {mlPredResult.context.historical_actual_count !== null
                            ? `${mlPredResult.context.historical_actual_count} reports`
                            : "N/A (Future Date)"}
                        </div>
                      </div>

                      <div className="p-3 bg-[#262626] border border-[#333333] space-y-1">
                        <span className="text-[10px] uppercase font-bold text-[#888888]">
                          Difference (Forecast - Actual)
                        </span>
                        <div className="font-black font-mono text-base text-[#EFECE6]">
                          {mlPredResult.context.prediction_error !== null
                            ? `${mlPredResult.context.prediction_error >= 0 ? "+" : ""}${mlPredResult.context.prediction_error.toFixed(2)}`
                            : "N/A"}
                        </div>
                      </div>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                      <div className="p-2.5 bg-[#262626] border border-[#333333]">
                        <span className="text-[#888888] block text-[10px] uppercase">Previous Day</span>
                        <span className="font-bold font-mono">{mlPredResult.context.baseline_prev_day}</span>
                      </div>
                      <div className="p-2.5 bg-[#262626] border border-[#333333]">
                        <span className="text-[#888888] block text-[10px] uppercase">Same Day Last Week</span>
                        <span className="font-bold font-mono">{mlPredResult.context.baseline_prev_week}</span>
                      </div>
                      <div className="p-2.5 bg-[#262626] border border-[#333333]">
                        <span className="text-[#888888] block text-[10px] uppercase">7-Day Average</span>
                        <span className="font-bold font-mono">{mlPredResult.context.recent_7d_mean.toFixed(2)}</span>
                      </div>
                      <div className="p-2.5 bg-[#262626] border border-[#333333]">
                        <span className="text-[#888888] block text-[10px] uppercase">Citywide Prev Day</span>
                        <span className="font-bold font-mono">{mlPredResult.context.citywide_trend_lag1}</span>
                      </div>
                    </div>

                    {mlPredResult.hotspots?.clusters && (
                      <div className="p-4 bg-[#262626] border border-[#333333] space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                          <span className="font-bold uppercase text-[#EFECE6]">
                            Local Hotspots in Area {mlPredResult.query.community_area}
                          </span>
                          <span className="font-mono text-[#AAAAAA]">
                            Total: {mlPredResult.hotspots.total_matching_clusters} | Cross-Boundary:{" "}
                            {mlPredResult.hotspots.cross_boundary_clusters_count}
                          </span>
                        </div>
                        {mlPredResult.hotspots.clusters.length === 0 ? (
                          <p className="text-xs text-[#AAAAAA]">
                            No dense local hotspots intersect this Community Area.
                          </p>
                        ) : (
                          <div className="space-y-1.5">
                            {mlPredResult.hotspots.clusters.map((c: any) => (
                              <div
                                key={c.hotspot_id}
                                className="flex flex-wrap items-center justify-between gap-2 p-2 bg-[#181818] border border-[#333333] text-xs"
                              >
                                <div>
                                  <span className="font-bold font-mono text-[#EFECE6]">
                                    Hotspot #{c.hotspot_id} (Rank {c.hotspot_rank})
                                  </span>{" "}
                                  <span className="text-[#AAAAAA]">- {c.top_crime_types}</span>
                                </div>
                                <div className="font-mono text-[#EFECE6]">
                                  {c.incident_count_in_area.toLocaleString()} in area /{" "}
                                  {c.incident_count_total.toLocaleString()} total ({c.radius_meters.toFixed(0)}m)
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* SECTION B: SPATIAL PROXIMITY CHECK (POST /api/predict-risk) */}
              <div className="p-6 bg-[#E8E4DA] border border-[#D6D1C7] space-y-5">
                <div>
                  <h3 className="text-xs font-bold uppercase text-[#111111]">
                    2. Check Historical Crime Proximity for Any Location
                  </h3>
                  <p className="text-[11px] text-[#555555] mt-0.5">
                    Pick a sample Chicago neighborhood or enter custom coordinates to measure distance to past high-crime areas
                  </p>
                </div>

                <div className="space-y-2">
                  <span className="text-[10px] font-bold text-[#666666] uppercase tracking-wider block">
                    Sample Chicago Locations:
                  </span>
                  <div className="flex flex-wrap gap-2">
                    {[
                      { name: "The Loop (Downtown)", lat: 41.8781, lon: -87.6298 },
                      { name: "River North (Area 8)", lat: 41.8996, lon: -87.6334 },
                      { name: "Austin (Area 25)", lat: 41.8900, lon: -87.7600 },
                      { name: "South Shore (Area 43)", lat: 41.7600, lon: -87.5700 },
                      { name: "Far South (Area 54)", lat: 41.6600, lon: -87.5600 },
                    ].map((p) => (
                      <button
                        key={p.name}
                        type="button"
                        onClick={() => {
                          setPredLat(p.lat);
                          setPredLon(p.lon);
                        }}
                        className="px-3 py-1.5 bg-[#EFECE6] border border-[#C8C2B4] text-xs font-bold uppercase text-[#111111] rounded-none"
                      >
                        {p.name}
                      </button>
                    ))}
                  </div>
                </div>

                <form onSubmit={handlePredict} className="space-y-4 pt-2">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-bold uppercase text-[#444444] mb-1">
                        Latitude (North)
                      </label>
                      <input
                        type="number"
                        step="0.0001"
                        value={predLat}
                        onChange={(e) => setPredLat(parseFloat(e.target.value))}
                        className="p-2 bg-[#EFECE6] border border-[#C8C2B4] w-full font-mono text-xs font-bold text-[#111111] rounded-none focus:outline-none"
                        required
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-bold uppercase text-[#444444] mb-1">
                        Longitude (West)
                      </label>
                      <input
                        type="number"
                        step="0.0001"
                        value={predLon}
                        onChange={(e) => setPredLon(parseFloat(e.target.value))}
                        className="p-2 bg-[#EFECE6] border border-[#C8C2B4] w-full font-mono text-xs font-bold text-[#111111] rounded-none focus:outline-none"
                        required
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-bold uppercase text-[#444444] mb-1">
                        Date
                      </label>
                      <input
                        type="date"
                        value={predDate}
                        onChange={(e) => setPredDate(e.target.value)}
                        className="p-2 bg-[#EFECE6] border border-[#C8C2B4] w-full font-mono text-xs font-bold text-[#111111] rounded-none focus:outline-none"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-bold uppercase text-[#444444] mb-1">
                        Time
                      </label>
                      <input
                        type="time"
                        value={predTime}
                        onChange={(e) => setPredTime(e.target.value)}
                        className="p-2 bg-[#EFECE6] border border-[#C8C2B4] w-full font-mono text-xs font-bold text-[#111111] rounded-none focus:outline-none"
                      />
                    </div>
                  </div>

                  <button
                    type="submit"
                    disabled={isPredicting}
                    className="w-full py-3 px-4 bg-[#111111] text-[#EFECE6] font-bold text-xs uppercase tracking-wider rounded-none"
                  >
                    {isPredicting ? "Checking..." : "Check Location Proximity [-&gt;]"}
                  </button>
                </form>
              </div>

              {predResult && (
                <div className="p-6 bg-[#181818] text-[#EFECE6] border border-[#333333] space-y-4">
                  <div className="flex items-center justify-between pb-3 border-b border-[#333333]">
                    <h4 className="font-bold text-xs uppercase text-[#EFECE6]">
                      Location Assessment Result
                    </h4>
                    <span className="font-mono text-xs text-[#AAAAAA]">
                      {predResult.status}
                    </span>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div className="p-3 bg-[#262626] border border-[#333333] space-y-1">
                      <span className="text-[10px] uppercase font-bold text-[#888888]">Historical Proximity Level</span>
                      <div className="font-bold text-sm text-[#EFECE6]">
                        {predResult.provisional_spatial_risk_tier}
                      </div>
                    </div>

                    <div className="p-3 bg-[#262626] border border-[#333333] space-y-1">
                      <span className="text-[10px] uppercase font-bold text-[#888888]">Distance to Nearest High-Crime Area</span>
                      <div className="font-black font-mono text-sm text-[#EFECE6]">
                        {predResult.distance_to_hotspot_km} km
                      </div>
                    </div>

                    <div className="p-3 bg-[#262626] border border-[#333333] space-y-1">
                      <span className="text-[10px] uppercase font-bold text-[#888888]">Nearest High-Crime Group</span>
                      <div className="font-bold font-mono text-sm text-[#EFECE6]">
                        Group #{predResult.nearest_hotspot.cluster_id} ({predResult.nearest_hotspot.incident_count} crimes)
                      </div>
                    </div>
                  </div>

                  <div className="p-3 bg-[#262626] border border-[#333333] text-xs text-[#AAAAAA] leading-relaxed">
                    <strong className="text-[#EFECE6]">Important Note: </strong>
                    {predResult.disclaimer}
                  </div>
                </div>
              )}

              <details className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] text-xs text-[#333333] leading-relaxed">
                <summary className="font-bold uppercase tracking-wider text-[#111111] cursor-pointer">
                  How Does This Work? &amp; View Technical Details
                </summary>
                <div className="mt-3 pt-3 border-t border-[#D6D1C7] space-y-2">
                  <p>
                    <strong>1. Area Daily Forecast:</strong> Uses a serialized Random Forest Regressor trained on 34
                    features (lagged crime counts, rolling averages, seasonal cycles, weather, and spatial cluster
                    indicators) to estimate daily crime volume and classify it into Low, Moderate, High, or Very High.
                  </p>
                  <p>
                    <strong>2. Location Proximity Check:</strong> Measures real-world surface distance from your
                    coordinates to all {clusters.length} identified crime group centers using the spherical Haversine
                    formula (R = 6,371.0088 km). Locations beyond 1.5 km are marked Lower Historical Concentration,
                    which does not mean completely safe.
                  </p>
                </div>
              </details>

              {/* Persisted History Table */}
              <div className="p-6 bg-[#E8E4DA] border border-[#D6D1C7] space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <h3 className="text-xs font-bold uppercase text-[#111111]">
                    Recent Area &amp; Location Checks
                  </h3>
                  <div className="flex flex-wrap items-center gap-2">
                    {(
                      [
                        { id: "all", label: "All" },
                        { id: "ml_forecast", label: "Area Forecasts" },
                        { id: "spatial_proximity", label: "Location Checks" },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => {
                          setHistoryTypeFilter(opt.id);
                          fetchPredictionHistory(opt.id);
                        }}
                        className={`px-2.5 py-1 text-[11px] font-bold uppercase rounded-none border ${
                          historyTypeFilter === opt.id
                            ? "bg-[#111111] text-[#EFECE6] border-[#111111]"
                            : "bg-[#EFECE6] text-[#111111] border-[#C8C2B4]"
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                    <span className="font-mono text-xs font-bold text-[#444444]">Storage: {historyBackend}</span>
                  </div>
                </div>

                {predHistory.length === 0 ? (
                  <p className="text-xs text-[#555555]">
                    No checks saved yet for this filter. Run a forecast or location check above to record it.
                  </p>
                ) : (
                  <div className="overflow-x-auto border border-[#D6D1C7]">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead>
                        <tr className="bg-[#DDD8CE] border-b border-[#D6D1C7] font-bold uppercase text-[#444444]">
                          <th className="p-3">ID</th>
                          <th className="p-3">Type</th>
                          <th className="p-3">Location / Area</th>
                          <th className="p-3">Result</th>
                          <th className="p-3">Risk Level</th>
                          <th className="p-3">Checked For</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#D6D1C7] font-mono">
                        {predHistory.map((h: any) => {
                          const isMl = h.prediction_type === "ml_forecast";
                          return (
                            <tr key={h.id}>
                              <td className="p-3 font-bold">#{h.id}</td>
                              <td className="p-3 font-sans font-bold uppercase text-[11px]">
                                {isMl ? "Area Forecast" : "Location Check"}
                              </td>
                              <td className="p-3">
                                {isMl
                                  ? `Community Area ${h.community_area}`
                                  : h.latitude !== null && h.longitude !== null
                                  ? `${h.latitude.toFixed(4)} deg N, ${h.longitude.toFixed(4)} deg W`
                                  : "N/A"}
                              </td>
                              <td className="p-3 font-bold">
                                {isMl ? (
                                  <span>
                                    {h.predicted_crime_count !== null
                                      ? `${h.predicted_crime_count.toFixed(2)} reports`
                                      : "N/A"}
                                    {h.historical_actual_count !== null && (
                                      <span className="text-[#555555] font-normal">
                                        {" "}
                                        (actual: {h.historical_actual_count})
                                      </span>
                                    )}
                                  </span>
                                ) : (
                                  <span>
                                    {h.nearest_cluster_id !== null ? `Group #${h.nearest_cluster_id}` : "N/A"}
                                    {h.distance_to_hotspot_km !== null && (
                                      <span className="text-[#555555] font-normal">
                                        {" "}
                                        ({h.distance_to_hotspot_km} km)
                                      </span>
                                    )}
                                  </span>
                                )}
                              </td>
                              <td className="p-3 font-sans">{h.risk_tier}</td>
                              <td className="p-3 text-[#555555]">{h.target_timestamp}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ════════════════ TAB 6: HOW IT WORKS AND ETHICS ════════════════ */}
          {activeTab === "methodology" && (
            <div className="max-w-4xl mx-auto space-y-6 pb-12">
              <div className="p-6 bg-[#E8E4DA] border border-[#D6D1C7] space-y-5 text-xs text-[#333333] leading-relaxed">
                <div className="pb-4 border-b border-[#D6D1C7]">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-[#111111]">
                    How This System Works and Protects Fairness
                  </h3>
                  <p className="text-[11px] text-[#555555] mt-0.5">
                    Plain-language overview for residents, community leaders, police officers, and city officials
                  </p>
                </div>

                <p>
                  This unified platform brings together two complementary capabilities using public Chicago crime reports
                  (2020-2025): (1) mapping where and when past crimes have concentrated, and (2) combining those
                  location patterns with time, seasonal, and weather factors to estimate area-level risk. It is designed
                  for community awareness and city resource planning, never for judging individuals or claiming any
                  neighborhood is completely risk-free.
                </p>

                <details className="p-4 bg-[#EFECE6] border border-[#D6D1C7]">
                  <summary className="font-bold uppercase text-[#111111] cursor-pointer">
                    How Does This Work? (High-Crime Area Grouping &amp; Predictive Modeling)
                  </summary>
                  <div className="mt-3 pt-3 border-t border-[#D6D1C7] space-y-2">
                    <p>
                      <strong>1. Grouping High-Crime Areas (DBSCAN):</strong> The system uses DBSCAN (Density-Based
                      Spatial Clustering of Applications with Noise) with a search radius of epsilon = 500 meters and
                      minimum samples = 50 reports for citywide corridors (29 groups), plus a finer 100-meter radius
                      (617 clusters) for local neighborhood hotspots. Scattered reports outside dense areas are kept
                      separate rather than forced into artificial circles.
                    </p>
                    <p>
                      <strong>2. Predictive Risk Modeling (Random Forest Regressor):</strong> Beyond mapping past
                      clusters, the platform&apos;s predictive pipeline integrates spatial cluster features with
                      time-of-day trends, seasonal patterns, historical lag indicators, and weather dynamics to estimate
                      daily crime counts and risk tiers across all 77 Community Areas.
                    </p>
                  </div>
                </details>

                <details className="p-4 bg-[#EFECE6] border border-[#D6D1C7]">
                  <summary className="font-bold uppercase text-[#111111] cursor-pointer">
                    View Technical Details (Haversine Distance &amp; Feature Engineering)
                  </summary>
                  <div className="mt-3 pt-3 border-t border-[#D6D1C7] space-y-2">
                    <p>
                      <strong>Spherical Haversine Distance:</strong> Treating geographic degrees as flat Cartesian
                      coordinates in Chicago introduces an error exceeding 34%. To eliminate distortion, coordinates are
                      converted to radians and distances are computed using the great-circle Haversine formula
                      (Earth radius R = 6,371.0088 km).
                    </p>
                    <p>
                      <strong>Feature Engineering &amp; Leakage Prevention:</strong> The predictive modeling pipeline
                      combines spatial proximity, temporal windows, seasonal cycles, and weather variables across 34
                      features, while strictly quarantining post-investigation fields (Arrest, IUCR, FBI Code) so
                      future-only outcomes never leak into risk estimates.
                    </p>
                  </div>
                </details>

                <details className="p-4 bg-[#EFECE6] border border-[#D6D1C7]">
                  <summary className="font-bold uppercase text-[#111111] cursor-pointer">
                    About This Analysis (Historical vs. Predictive &amp; Ethical Safeguards)
                  </summary>
                  <div className="mt-3 pt-3 border-t border-[#D6D1C7] space-y-2">
                    <p>
                      <strong>Historical Analysis vs. Future Prediction:</strong> DBSCAN clusters show where past crime
                      reports concentrated, while the forecasting model estimates area-level daily volume. Neither predicts
                      individual behavior, and a location far from a cluster should never be described as completely safe.
                    </p>
                    <p>
                      <strong>No Demographic Attributes:</strong> Race, ethnicity, income, and personal identifiers are strictly excluded from all models.
                    </p>
                    <p>
                      <strong>Leakage Prevention:</strong> Post-arrest fields (Arrest, IUCR, FBI Code) are quarantined and barred from feature pipelines.
                    </p>
                    <p>
                      <strong>Resource Allocation Context:</strong> Outputs serve as decision support for municipal resource allocation, never automated punitive actions.
                    </p>
                  </div>
                </details>
              </div>
            </div>
          )}

          {/* ════════════════ TAB 7: TERMS AND PRIVACY POLICY ════════════════ */}
          {activeTab === "governance" && (
            <div className="max-w-4xl mx-auto space-y-6 pb-12">
              <div className="p-6 bg-[#E8E4DA] border border-[#D6D1C7] space-y-6 text-xs text-[#333333] leading-relaxed">
                <div className="pb-4 border-b border-[#D6D1C7]">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-[#111111]">
                    Terms of Service and Privacy Policy
                  </h3>
                  <p className="text-[11px] text-[#555555] mt-0.5">
                    Public research terms, ethical use rules, and privacy protections
                  </p>
                </div>

                <div className="space-y-2">
                  <h4 className="font-bold uppercase text-[#111111]">
                    Terms of Service
                  </h4>
                  <p>
                    <strong>1. Public Research &amp; Planning Purpose:</strong> This platform is built for academic
                    evaluation, public data transparency, and municipal resource planning research.
                  </p>
                  <p>
                    <strong>2. Non-Punitive Use Restriction:</strong> Outputs, risk levels, forecasts, or group
                    locations must never be used for punitive policing, individual profiling, bail decisions, or
                    commercial underwriting.
                  </p>
                  <p>
                    <strong>3. As-Is Provision:</strong> The software is provided as-is without warranties. No
                    guarantees are made regarding future safety or operational outcomes.
                  </p>
                </div>

                <div className="space-y-2 pt-4 border-t border-[#D6D1C7]">
                  <h4 className="font-bold uppercase text-[#111111]">
                    Privacy Policy and Data Ethics
                  </h4>
                  <p>
                    <strong>1. Zero Personal Information:</strong> In line with Chicago Police Department public data
                    standards, all incident locations are anonymized to the block level. No names, phone numbers, or
                    victim identities are collected or stored.
                  </p>
                  <p>
                    <strong>2. Minimal Query Logging:</strong> Coordinates and area queries submitted in the assessment
                    tab are used only to compute results and display recent check history. No cookies, IP tracking, or
                    browser fingerprinting are used.
                  </p>
                  <p>
                    <strong>3. Bias &amp; Leakage Prevention:</strong> Demographic attributes and post-investigation
                    fields (Arrest, IUCR, Description) are excluded from predictive modeling to prevent bias
                    amplification.
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
