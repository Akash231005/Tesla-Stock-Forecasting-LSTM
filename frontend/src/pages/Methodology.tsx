import { CheckCircle2, Rocket, Code2, LineChart, FlaskConical, LayoutDashboard } from "lucide-react";

export default function Methodology() {
    return (
        <div className="space-y-8 fade-in max-w-4xl">
            <div>
                <h1 className="text-3xl font-bold">Methodology & About</h1>
                <p className="text-muted mt-2">
                    An overview of the end-to-end Machine Learning pipeline that powers this forecasting platform.
                </p>
            </div>

            <div className="space-y-6">
                <div className="bg-surface border border-border p-6 rounded-xl flex gap-4">
                    <div className="shrink-0 text-primary">
                        <LineChart size={28} />
                    </div>
                    <div>
                        <h3 className="text-xl font-bold mb-2 text-white">1. Data Extraction & Feature Engineering</h3>
                        <p className="text-sm text-zinc-400 mb-4 leading-relaxed">
                            We sourced historical OHLCV (Open, High, Low, Close, Volume) data for Tesla (TSLA). Beyond raw prices, the pipeline engineered 20+ technical indicators, including Simple Moving Averages (10, 20, 50), Exponential Moving Averages, Relative Strength Index (RSI), MACD, Bollinger Bands, and rolling price volatility. This structural transformation was vital for the models to learn momentum.
                        </p>
                        <div className="flex gap-2">
                            <span className="text-xs bg-zinc-800 text-zinc-300 px-3 py-1 rounded-full border border-zinc-700">pandas</span>
                            <span className="text-xs bg-zinc-800 text-zinc-300 px-3 py-1 rounded-full border border-zinc-700">numpy</span>
                            <span className="text-xs bg-zinc-800 text-zinc-300 px-3 py-1 rounded-full border border-zinc-700">Technical Indicators</span>
                        </div>
                    </div>
                </div>

                <div className="bg-surface border border-border p-6 rounded-xl flex gap-4">
                    <div className="shrink-0 text-[#3b82f6]">
                        <FlaskConical size={28} />
                    </div>
                    <div>
                        <h3 className="text-xl font-bold mb-2 text-white">2. Model Selection & Cross-Validation</h3>
                        <p className="text-sm text-zinc-400 mb-4 leading-relaxed">
                            Several distinct architectures were benchmarked: Linear Regression and Random Forest (Traditional ML), alongside LSTM and GRU (Deep Learning). We utilized Walk-Forward Validation instead of K-Fold because time-series data must maintain its arrow of time to avoid look-ahead bias (data leakage).
                        </p>
                        <div className="flex gap-2">
                            <span className="text-xs bg-zinc-800 text-zinc-300 px-3 py-1 rounded-full border border-zinc-700">scikit-learn</span>
                            <span className="text-xs bg-zinc-800 text-zinc-300 px-3 py-1 rounded-full border border-zinc-700">Walk-Forward Eval</span>
                        </div>
                    </div>
                </div>

                <div className="bg-surface border border-border p-6 rounded-xl flex gap-4">
                    <div className="shrink-0 text-[#a855f7]">
                        <Code2 size={28} />
                    </div>
                    <div>
                        <h3 className="text-xl font-bold mb-2 text-white">3. Network Architecture (Enhanced LSTM)</h3>
                        <p className="text-sm text-zinc-400 mb-4 leading-relaxed">
                            The winning configuration was a dual-layer Long Short-Term Memory (LSTM) network built in Keras/TensorFlow. Utilizing a 60-day historical context window across exactly 26 scaled features, it predicts the continuous closing price for the next trading day. MinMax scalers were strictly confined to the training set distribution to prevent test set contamination.
                        </p>
                        <div className="flex gap-2">
                            <span className="text-xs bg-zinc-800 text-zinc-300 px-3 py-1 rounded-full border border-zinc-700">TensorFlow/Keras</span>
                            <span className="text-xs bg-zinc-800 text-zinc-300 px-3 py-1 rounded-full border border-zinc-700">Sequence Padding</span>
                        </div>
                    </div>
                </div>

                <div className="bg-surface border border-border p-6 rounded-xl flex gap-4">
                    <div className="shrink-0 text-emerald-500">
                        <LayoutDashboard size={28} />
                    </div>
                    <div>
                        <h3 className="text-xl font-bold mb-2 text-white">4. API & Application Infrastructure</h3>
                        <p className="text-sm text-zinc-400 mb-4 leading-relaxed">
                            To productionize inference, the python ML scripts were refactored into a FastAPI backend service capable of running inference sequentially from the trained `.keras` artifact. A React/TypeScript modern web application connects to these endpoints to provide end-users with interactive charts, error tracking, and feature explainability dashboards.
                        </p>
                        <div className="flex gap-2">
                            <span className="text-xs bg-zinc-800 text-zinc-300 px-3 py-1 rounded-full border border-zinc-700">FastAPI</span>
                            <span className="text-xs bg-zinc-800 text-zinc-300 px-3 py-1 rounded-full border border-zinc-700">React + Vite</span>
                            <span className="text-xs bg-zinc-800 text-zinc-300 px-3 py-1 rounded-full border border-zinc-700">Tailwind CSS</span>
                        </div>
                    </div>
                </div>
            </div>

            <div className="flex items-center gap-2 text-zinc-500 text-sm justify-center py-8">
                <CheckCircle2 size={16} className="text-primary" /> Application complete and ready for production inference.
            </div>
        </div>
    );
}
