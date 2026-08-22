import { useEffect, useState } from "react";
import { getHistoricalData, predict } from "../services/api";
import KpiCard from "../components/KpiCard";
import PriceChart from "../components/PriceChart";
import { Zap, Activity, Clock, TrendingUp, AlertTriangle } from "lucide-react";
import { ResponsiveContainer, AreaChart, Area, XAxis, YAxis, Tooltip, CartesianGrid } from 'recharts';

export default function Forecast() {
    const [history, setHistory] = useState<any[]>([]);
    const [forecastData, setForecastData] = useState<any>(null);
    const [loading, setLoading] = useState(true);
    const [running, setRunning] = useState(false);

    useEffect(() => {
        async function load() {
            try {
                setLoading(true);
                const [histData, predData] = await Promise.all([
                    getHistoricalData("6m"), // load 6m for clearer short term view
                    predict()
                ]);
                setHistory(histData);
                setForecastData(predData);
            } catch (err: any) {
                console.error(err);
            } finally {
                setLoading(false);
            }
        }
        load();
    }, []);

    const handleRunForecast = async () => {
        setRunning(true);
        try {
            // Re-run the API payload explicitly
            const freshPrediction = await predict();
            setForecastData(freshPrediction);
        } catch (err: any) {
            console.error(err);
        } finally {
            setRunning(false);
        }
    };

    if (loading) return <div className="p-8 text-center text-muted animate-pulse">Loading forecast models...</div>;

    // Prepare chart data combining historical actuals and the single forecast point
    const chartData = history.map(d => ({
        Date: d.Date,
        Actual: d.Close,
        Predicted: null
    }));

    if (forecastData && chartData.length > 0) {
        const lastPoint = chartData[chartData.length - 1];
        // Attach forecast connection point
        lastPoint.Predicted = lastPoint.Actual;

        // Create new future date string dummy
        const lastDate = new Date(lastPoint.Date);
        lastDate.setDate(lastDate.getDate() + 1);

        chartData.push({
            Date: lastDate.toISOString().split("T")[0] + " (Forecast)",
            Actual: null,
            Predicted: forecastData.predicted_close
        });
    }

    return (
        <div className="space-y-6 fade-in">
            <div>
                <h1 className="text-2xl font-bold">Next Trading Day Forecast</h1>
                <p className="text-muted text-sm mt-1">Deep Learning target projection based on Enhanced LSTM architecture.</p>
            </div>

            {forecastData && (
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6 mb-6">
                    <div className="lg:col-span-1 bg-surface border border-primary/30 p-6 rounded-xl flex flex-col items-center justify-center text-center shadow-[0_0_15px_rgba(16,185,129,0.1)] relative overflow-hidden">
                        <h2 className="text-sm font-semibold text-zinc-400 mb-2 uppercase tracking-wide">Predicted Close</h2>
                        <div className="text-5xl font-black text-white tracking-tight break-words mb-2">
                            ${forecastData.predicted_close.toFixed(2)}
                        </div>
                        <div className={`mt-2 flex items-center font-bold px-3 py-1.5 rounded-full text-sm ${forecastData.predicted_change_percent >= 0 ? "bg-primary/20 text-primary" : "bg-negative/20 text-negative"}`}>
                            {forecastData.predicted_change_percent >= 0 ? <TrendingUp size={16} className="mr-1.5" /> : <TrendingUp size={16} className="mr-1.5 rotate-180" />}
                            {forecastData.predicted_change_percent > 0 ? "+" : ""}{forecastData.predicted_change_percent.toFixed(2)}% ({forecastData.direction})
                        </div>

                        <button
                            onClick={handleRunForecast}
                            disabled={running}
                            className="mt-6 px-6 py-2.5 bg-primary text-zinc-950 font-bold rounded-lg hover:bg-emerald-400 transition-colors w-full flex items-center justify-center disabled:opacity-50"
                        >
                            {running ? <span className="flex items-center"><Activity className="animate-spin mr-2" size={18} /> Running Inference...</span> : <span className="flex items-center"><Zap className="mr-2" size={18} /> Re-run Forecast</span>}
                        </button>
                    </div>

                    <div className="lg:col-span-2 grid grid-cols-2 gap-4">
                        <KpiCard
                            title="Last Available Date"
                            value={forecastData.last_available_date}
                            icon={<Clock size={20} />}
                        />
                        <KpiCard
                            title="Latest Actual Close"
                            value={`$${forecastData.last_close.toFixed(2)}`}
                            icon={<Activity size={20} />}
                        />
                        <KpiCard
                            title="Active Model"
                            value={forecastData.model}
                            subtitle="60-day Lookback"
                        />
                        <KpiCard
                            title="Forecast Horizon"
                            value={forecastData.forecast_horizon.replace(/_/g, " ")}
                            subtitle="1 Step Ahead"
                        />
                    </div>
                </div>
            )}

            <div className="bg-surface border border-border p-5 rounded-xl">
                <h2 className="text-lg font-bold mb-4">Historical vs Forecast Trajectory</h2>
                <div className="h-[400px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={chartData} margin={{ top: 20, right: 20, left: -20, bottom: 0 }}>
                            <defs>
                                <linearGradient id="colorActual" x1="0" y1="0" x2="0" y2="1">
                                    <stop offset="5%" stopColor="#10b981" stopOpacity={0.3} />
                                    <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
                                </linearGradient>
                                <linearGradient id="colorPredicted" x1="0" y1="0" x2="0" y2="1">
                                    <stop offset="5%" stopColor="#eab308" stopOpacity={0.4} />
                                    <stop offset="95%" stopColor="#eab308" stopOpacity={0} />
                                </linearGradient>
                            </defs>
                            <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#27272a" />
                            <XAxis dataKey="Date" tick={{ fill: '#a1a1aa', fontSize: 12 }} tickLine={false} axisLine={false} />
                            <YAxis domain={['auto', 'auto']} tick={{ fill: '#a1a1aa', fontSize: 12 }} tickLine={false} axisLine={false} tickFormatter={(val) => `$${val}`} />
                            <Tooltip
                                contentStyle={{ backgroundColor: '#18181b', border: '1px solid #27272a', borderRadius: '8px' }}
                                itemStyle={{ color: '#fff' }}
                                labelStyle={{ color: '#a1a1aa', marginBottom: '4px' }}
                                formatter={(value: any, name: string) => [`$${Number(value).toFixed(2)}`, name]}
                            />
                            <Area type="monotone" dataKey="Actual" stroke="#10b981" strokeWidth={2} fillOpacity={1} fill="url(#colorActual)" animationDuration={800} />
                            <Area type="monotone" dataKey="Predicted" stroke="#eab308" strokeWidth={2} strokeDasharray="5 5" fillOpacity={1} fill="url(#colorPredicted)" animationDuration={800} />
                        </AreaChart>
                    </ResponsiveContainer>
                </div>

                <div className="mt-4 p-4 bg-zinc-900 border border-zinc-800 rounded-lg flex gap-3 text-sm text-zinc-400">
                    <AlertTriangle className="shrink-0 text-amber-500" size={18} />
                    <p>
                        The highlighted <strong className="text-amber-500">Predicted</strong> point represents an out-of-sample generation step based entirely on historical parameters. This forecast cannot account for real-time market sentiment or unpredictable market events.
                    </p>
                </div>
            </div>
        </div>
    );
}
