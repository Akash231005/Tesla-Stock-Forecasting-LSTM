import { useEffect, useState } from "react";
import { getHistoricalData } from "../services/api";
import { ResponsiveContainer, ComposedChart, Area, XAxis, YAxis, Tooltip, CartesianGrid, Line, Bar } from 'recharts';
import KpiCard from "../components/KpiCard";
import { CheckSquare, Square, TrendingUp, Activity } from "lucide-react";

export default function MarketAnalysis() {
    const [data, setData] = useState<any[]>([]);
    const [loading, setLoading] = useState(true);
    const [period, setPeriod] = useState("1y");

    // States to toggle indicators
    const [showSMA20, setShowSMA20] = useState(true);
    const [showSMA50, setShowSMA50] = useState(false);
    const [showBollinger, setShowBollinger] = useState(false);
    const [showVolume, setShowVolume] = useState(true);

    useEffect(() => {
        async function load() {
            try {
                setLoading(true);
                const hist = await getHistoricalData(period);
                setData(hist);
            } catch (err) {
                console.error(err);
            } finally {
                setLoading(false);
            }
        }
        load();
    }, [period]);

    if (loading) return <div className="p-8 text-center text-muted animate-pulse">Loading technical analysis data...</div>;

    return (
        <div className="space-y-6 fade-in">
            <div>
                <h1 className="text-2xl font-bold">Market Analysis & Fundamentals</h1>
                <p className="text-muted text-sm mt-1">Explore historical OHLCV data alongside technical indicators built during the feature engineering phase.</p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
                <div className="lg:col-span-1 space-y-6">
                    <div className="bg-surface border border-border p-5 rounded-xl">
                        <h3 className="text-sm font-bold mb-4 uppercase tracking-wide text-zinc-400">Timeframe</h3>
                        <div className="flex flex-wrap gap-2">
                            {['1m', '6m', '1y', '3y', 'all'].map(p => (
                                <button
                                    key={p}
                                    onClick={() => setPeriod(p)}
                                    className={`flex-1 py-2 rounded-md text-sm font-medium transition-colors ${period === p ? 'bg-primary text-zinc-950 font-bold' : 'bg-zinc-800/50 text-zinc-400 hover:text-white'}`}
                                >
                                    {p.toUpperCase()}
                                </button>
                            ))}
                        </div>
                    </div>

                    <div className="bg-surface border border-border p-5 rounded-xl">
                        <h3 className="text-sm font-bold mb-4 uppercase tracking-wide text-zinc-400">Overlays & Indicators</h3>
                        <div className="space-y-3">
                            <label className="flex items-center gap-3 cursor-pointer group">
                                <div onClick={() => setShowSMA20(!showSMA20)} className="text-zinc-400 group-hover:text-white transition-colors">
                                    {showSMA20 ? <CheckSquare className="text-primary" /> : <Square />}
                                </div>
                                <span className="text-sm group-hover:text-white">SMA (20-day)</span>
                            </label>

                            <label className="flex items-center gap-3 cursor-pointer group">
                                <div onClick={() => setShowSMA50(!showSMA50)} className="text-zinc-400 group-hover:text-white transition-colors">
                                    {showSMA50 ? <CheckSquare className="text-[#3b82f6]" /> : <Square />}
                                </div>
                                <span className="text-sm group-hover:text-white">SMA (50-day)</span>
                            </label>

                            <label className="flex items-center gap-3 cursor-pointer group">
                                <div onClick={() => setShowBollinger(!showBollinger)} className="text-zinc-400 group-hover:text-white transition-colors">
                                    {showBollinger ? <CheckSquare className="text-[#a855f7]" /> : <Square />}
                                </div>
                                <span className="text-sm group-hover:text-white">Bollinger Bands</span>
                            </label>

                            <label className="flex items-center gap-3 cursor-pointer group">
                                <div onClick={() => setShowVolume(!showVolume)} className="text-zinc-400 group-hover:text-white transition-colors">
                                    {showVolume ? <CheckSquare className="text-[#64748b]" /> : <Square />}
                                </div>
                                <span className="text-sm group-hover:text-white">Trading Volume</span>
                            </label>
                        </div>
                    </div>

                    <div className="bg-blue-500/5 border border-blue-500/20 p-4 rounded-xl text-xs text-blue-200">
                        <h4 className="font-semibold text-blue-400 mb-1 flex items-center gap-1.5"><Activity size={14} /> Indicator Note</h4>
                        These indicators (SMA, Bollinger, RSI, MACD, etc) are the exact pre-calculated targets evaluated as inputs into the Keras LSTM Model. They are rendered directly from the ML feature extraction pipeline.
                    </div>
                </div>

                <div className="lg:col-span-3 bg-surface border border-border p-5 rounded-xl">
                    <h2 className="text-lg font-bold mb-6">Interactive Price Movement</h2>
                    <div className="h-[450px] w-full">
                        <ResponsiveContainer width="100%" height="100%">
                            <ComposedChart data={data} margin={{ top: 10, right: 0, left: -20, bottom: 0 }}>
                                <defs>
                                    <linearGradient id="colorCloseMA" x1="0" y1="0" x2="0" y2="1">
                                        <stop offset="5%" stopColor="#10b981" stopOpacity={0.2} />
                                        <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
                                    </linearGradient>
                                </defs>
                                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#27272a" />
                                <XAxis dataKey="Date" tick={{ fill: '#a1a1aa', fontSize: 12 }} tickLine={false} axisLine={false} minTickGap={30} />
                                <YAxis yAxisId="price" domain={['auto', 'auto']} tick={{ fill: '#a1a1aa', fontSize: 12 }} tickLine={false} axisLine={false} tickFormatter={(val) => `$${val}`} />
                                {showVolume && <YAxis yAxisId="vol" orientation="right" tick={false} axisLine={false} />}

                                <Tooltip
                                    contentStyle={{ backgroundColor: '#18181b', border: '1px solid #27272a', borderRadius: '8px' }}
                                    itemStyle={{ color: '#fff' }}
                                    labelStyle={{ color: '#a1a1aa', marginBottom: '4px' }}
                                    formatter={(value: any, name: string) => {
                                        if (name === 'Volume') return [(Number(value) / 1000000).toFixed(2) + "M", name];
                                        return [`$${Number(value).toFixed(2)}`, name];
                                    }}
                                />

                                {/* Volume Background */}
                                {showVolume && <Bar yAxisId="vol" dataKey="Volume" fill="#27272a" isAnimationActive={false} />}
                                {showVolume && <Area yAxisId="vol" type="step" dataKey="Volume" fill="#27272a" stroke="none" fillOpacity={0.3} />}

                                {/* Main Close Line */}
                                <Area yAxisId="price" type="monotone" dataKey="Close" stroke="#10b981" strokeWidth={2} fillOpacity={1} fill="url(#colorCloseMA)" animationDuration={600} />

                                {/* Overlays */}
                                {showSMA20 && <Line yAxisId="price" type="monotone" dataKey="sma_20" name="SMA-20" stroke="#f59e0b" strokeWidth={1.5} dot={false} animationDuration={600} />}
                                {showSMA50 && <Line yAxisId="price" type="monotone" dataKey="sma_50" name="SMA-50" stroke="#3b82f6" strokeWidth={1.5} dot={false} animationDuration={600} />}

                                {/* Bollinger Bands */}
                                {showBollinger && <Line yAxisId="price" type="monotone" dataKey="bb_upper" name="BB Upper" stroke="#a855f7" strokeWidth={1} strokeDasharray="4 4" dot={false} animationDuration={600} />}
                                {showBollinger && <Line yAxisId="price" type="monotone" dataKey="bb_lower" name="BB Lower" stroke="#a855f7" strokeWidth={1} strokeDasharray="4 4" dot={false} animationDuration={600} />}
                            </ComposedChart>
                        </ResponsiveContainer>
                    </div>
                </div>
            </div>
        </div>
    );
}
