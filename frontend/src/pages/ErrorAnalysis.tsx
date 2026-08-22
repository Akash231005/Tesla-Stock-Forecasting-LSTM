import { useEffect, useState } from "react";
import { getErrors } from "../services/api";
import { AlertCircle } from "lucide-react";

export default function ErrorAnalysis() {
    const [data, setData] = useState<any[]>([]);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        async function load() {
            try {
                const errs = await getErrors();
                setData(errs);
            } catch (err) {
                console.error(err);
            } finally {
                setLoading(false);
            }
        }
        load();
    }, []);

    if (loading) return <div className="p-8 text-center text-muted animate-pulse">Loading error analysis...</div>;
    if (!data || data.length === 0) return <div className="p-8 text-center text-muted">No error data available</div>;

    return (
        <div className="space-y-6 fade-in">
            <div>
                <h1 className="text-2xl font-bold">Error Analysis: Worst Misses</h1>
                <p className="text-muted text-sm mt-1">Reviewing the largest deviations between predicted prices and actual prices on the Test set.</p>
            </div>

            <div className="bg-surface border border-border rounded-xl overflow-hidden">
                <div className="p-5 border-b border-border flex items-start gap-4 bg-orange-500/5">
                    <AlertCircle className="text-orange-500 shrink-0 mt-0.5" />
                    <p className="text-sm text-zinc-300">
                        <strong>Where does the model fail?</strong> The largest absolute errors typically occur during sudden market sentiment shifts, major company announcements, or macro-economic shocks. Time-series models based strictly on price/volume history cannot anticipate unpriced external catalysts.
                    </p>
                </div>

                <div className="overflow-x-auto">
                    <table className="w-full text-sm text-left">
                        <thead className="text-xs text-zinc-400 bg-zinc-900/50 uppercase border-b border-border">
                            <tr>
                                <th className="px-6 py-4 font-semibold">Date</th>
                                <th className="px-6 py-4 font-semibold">Actual Close</th>
                                <th className="px-6 py-4 font-semibold">Predicted</th>
                                <th className="px-6 py-4 font-semibold">Residual (Error)</th>
                                <th className="px-6 py-4 font-semibold text-orange-400">Absolute Error</th>
                            </tr>
                        </thead>
                        <tbody>
                            {data.map((row, i) => (
                                <tr key={i} className="border-b border-zinc-800/50 hover:bg-zinc-800/20">
                                    <td className="px-6 py-4 font-medium text-white">{row.Date}</td>
                                    <td className="px-6 py-4">${row.Actual.toFixed(2)}</td>
                                    <td className="px-6 py-4">${row.Predicted.toFixed(2)}</td>
                                    <td className={`px-6 py-4 ${row.Residual > 0 ? "text-primary" : "text-negative"}`}>
                                        {row.Residual > 0 ? "+" : ""}{row.Residual.toFixed(2)}
                                    </td>
                                    <td className="px-6 py-4 font-bold text-orange-400 font-mono">${row.AbsoluteError.toFixed(2)}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    );
}
