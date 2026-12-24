export function count(value: number) {
  return value.toLocaleString("en");
}

export function usd(value: number) {
  const digits =
    value >= 0.1 || value === 0
      ? { minimumFractionDigits: 2, maximumFractionDigits: 2 }
      : { maximumSignificantDigits: 2 };
  return `${value.toLocaleString("en", digits)}\u00a0USD`;
}

export function fileSize(bytes: number) {
  const [value, unit] =
    bytes >= 1e9
      ? [bytes / 1e9, "GB"]
      : bytes >= 1e6
        ? [bytes / 1e6, "MB"]
        : [bytes / 1e3, "KB"];
  return `${value.toLocaleString("en", { maximumFractionDigits: value < 10 ? 1 : 0 })}\u00a0${unit}`;
}

export function duration(seconds: number) {
  const total = Math.max(1, Math.round(seconds));
  if (total < 60) return `${total}\u00a0s`;
  const rest = total % 60;
  return `${Math.floor(total / 60)}\u00a0min${rest ? `\u00a0${rest}\u00a0s` : ""}`;
}

export function localTime(iso: string) {
  return new Date(iso).toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}
