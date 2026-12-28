import { AlertCircle, CheckCircle2, Clock, Loader2 } from "lucide-react";
import type { DocumentStatus } from "../types/api";

interface StatusBadgeProps {
  status: DocumentStatus;
}

const STATUS_STYLES: Record<
  DocumentStatus,
  { label: string; classes: string; icon: typeof CheckCircle2; spin?: boolean }
> = {
  completed: {
    label: "Completed",
    classes: "bg-emerald-50 text-emerald-700 ring-emerald-600/20",
    icon: CheckCircle2,
  },
  processing: {
    label: "Processing",
    classes: "bg-amber-50 text-amber-700 ring-amber-600/20",
    icon: Loader2,
    spin: true,
  },
  uploaded: {
    label: "Uploaded",
    classes: "bg-sky-50 text-sky-700 ring-sky-600/20",
    icon: Clock,
  },
  failed: {
    label: "Failed",
    classes: "bg-rose-50 text-rose-700 ring-rose-600/20",
    icon: AlertCircle,
  },
};

export function StatusBadge({ status }: StatusBadgeProps) {
  const config = STATUS_STYLES[status] ?? STATUS_STYLES.uploaded;
  const Icon = config.icon;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ring-inset ${config.classes}`}
    >
      <Icon className={`h-3.5 w-3.5 ${config.spin ? "animate-spin" : ""}`} aria-hidden="true" />
      {config.label}
    </span>
  );
}
