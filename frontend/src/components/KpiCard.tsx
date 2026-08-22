import { ReactNode } from "react";

interface KpiCardProps {
    title: string;
    value: string | number;
    subtitle?: string;
    icon?: ReactNode;
    trend?: {
        value: number;
        label?: string;
    };
}

export default function KpiCard({ title, value, subtitle, icon, trend }: KpiCardProps) {
    return (
        <div className="bg-surface border border-border rounded-xl p-5 flex flex-col hover:border-zinc-700 transition-colors">
            <div className="flex items-center justify-between mb-4">
                <h3 className="text-sm font-medium text-muted">{title}</h3>
                {icon && <div className="text-zinc-500">{icon}</div>}
            </div>

            <div className="flex items-end justify-between">
                <div>
                    <div className="text-2xl font-bold text-white">{value}</div>
                    {subtitle && <div className="text-xs text-muted mt-1">{subtitle}</div>}
                </div>

                {trend && (
                    <div className={`flex items-center text-xs font-medium px-2 py-1 rounded-md ${trend.value >= 0 ? "bg-primary/10 text-primary" : "bg-negative/10 text-negative"}`}>
                        {trend.value >= 0 ? "↑" : "↓"} {Math.abs(trend.value).toFixed(2)}%
                        {trend.label && <span className="ml-1 opacity-80">{trend.label}</span>}
                    </div>
                )}
            </div>
        </div>
    );
}
