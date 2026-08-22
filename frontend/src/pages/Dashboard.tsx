import { useEffect, useState } from "react";
import { getOverview, getHistoricalData, predict } from "../services/api";
import KpiCard from "../components/KpiCard";
import PriceChart from "../components/PriceChart";
import { Activity, Droplet, DollarSign, Brain, BarChart3, TrendingUp, Calendar, AlertTriangle } from "lucide-react";
import { Link } from "react-router-dom";

export default function Dashboard() {
    const [overview, setOverview] = useState<any>(null);
    const [history, setHistory] = useState<any[]>([]);
    const [forecastPreview, setForecastPreview] = useState<any>(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState("");

    const [period, setPeriod] = useState("1y");

    useEffect(() => {
        async function load() {
            try {
                setLoading(true);
                const [ovData, histData, predData] = await Promise.all([
                    getOverview(),
                    getHistoricalData(period),
                    predict()
                ]);
                setOverview(ovData);
                setHistory(histData);
                setForecastPreview(predData);
                setError("");
            } catch (err: any) {
                setError(err.message || "Unable to connect to the forecasting service.");
            } finally {
                setLoading(false);
            }
        }
        load();
    }, [period]);

    if (loading) return <div className="p-8 text-center text-muted animate-pulse">Loading dashboard...</div>;
    if (error) return (
        <div className="p-8 text-center">
            <AlertTriangle className="mx-auto text-negative mb-4" size={48} />
            <h2 className="text-xl font-bold mb-2">Service Unavailable</h2>
            <p className="text-muted mb-4">{error}</p>
            <button onClick={() => window.location.reload()} className="px-4 py-2 bg-zinc-800 rounded-md hover:bg-zinc-700">Retry Connection</button>
        </div>
    );

    return (
        <div className="space-y-6 fade-in">
            <div>
                <h1 className="text-2xl font-bold">Dashboard</h1>
                <p className="text-muted text-sm mt-1">High-level overview of TSLA market data and model performance.</p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                <KpiCard
                    title="Latest Close Price"
                    value={`$${overview.latest_close.toFixed(2)}`}
                    subtitle={overview.latest_available_date}
                    icon={<DollarSign size={20} />}
                    trend={{ value: overview.daily_return * 100 }}
                />
                <KpiCard
                    title="Market Volatility (21d)"
                    value={(overview.volatility * 100).toFixed(2) + "%"}
                    icon={<Activity size={20} />}
                />
                <KpiCard
                    title="Selected Model"
                    value={overview.selected_model}
                    subtitle="Trained on full OHLCV"
                    icon={<Brain size={20} />}
                />
                <KpiCard
                    title="Forecast Direction"
                    value={forecastPreview.direction}
                    subtitle={`Next step expected change: ${forecastPreview.predicted_change_percent.toFixed(2)}%`}
                    icon={<TrendingUp size={20} className={forecastPreview.direction === "UP" ? "text-primary" : "text-negative"} />}
                />
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                <div className="lg:col-span-2 bg-surface border border-border p-5 rounded-xl flex flex-col">
                    <div className="flex items-center justify-between mb-4">
                        <h2 className="text-lg font-bold">TSLA Price History</h2>
                        <div className="flex bg-zinc-800 rounded-lg p-1">
                            {['1m', '6m', '1y', '3y', 'all'].map(p => (
                                <button
                                    key={p}
                                    onClick={() => setPeriod(p)}
                                    className={`px-3 py-1 rounded-md text-xs font-medium transition-colors ${period === p ? 'bg-zinc-700 text-white' : 'text-zinc-400 hover:text-white'}`}
                                >
                                    {p.toUpperCase()}
                                </button>
                            ))}
                        </div>
                    </div>
                    <div className="flex-1 min-h-[350px]">
                        <PriceChart data={history} />
                    </div>
                </div>

                <div className="space-y-6">
                    <div className="bg-surface border border-border p-5 rounded-xl">
                        <h2 className="text-lg font-bold mb-4">Forecast Preview</h2>
                        <div className="space-y-4">
                            <div className="p-4 bg-zinc-800/50 rounded-lg">
                                <div className="text-sm text-muted mb-1">Predicted Next Close</div>
                                <div className="text-3xl font-bold flex items-center gap-3">
                                    ${forecastPreview.predicted_close.toFixed(2)}
                                </div>
                                <div className={`mt-2 text-sm flex items-center font-medium ${forecastPreview.predicted_change_percent >= 0 ? "text-primary" : "text-negative"}`}>
                                    {forecastPreview.predicted_change_percent >= 0 ? "↑" : "↓"} {Math.abs(forecastPreview.predicted_change_percent).toFixed(2)}% expected change
                                </div>
                            </div>
                            <Link to="/forecast" className="block w-full py-2.5 bg-zinc-100 text-zinc-900 text-sm font-semibold rounded-lg text-center hover:bg-white transition-colors">
                                Open Full Forecast
                            </Link>
                        </div>
                    </div>

                    <div className="bg-zinc-900 border border-zinc-800 p-4 rounded-xl text-xs text-muted">
                        <h4 className="font-semibold text-zinc-400 mb-2 flex items-center gap-1.5"><AlertTriangle size={14} /> Disclaimer</h4>
                        Educational project. Forecasts are generated strictly from historical data using time-series machine learning models and do not constitute financial advice. Predictions are mathematically derived experiments.
                    </div>
                </div>
            </div>
        </div>
    );
}
