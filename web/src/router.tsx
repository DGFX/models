import {
  type AnchorHTMLAttributes,
  type MouseEvent,
  useSyncExternalStore,
} from "react";

const listeners = new Set<() => void>();

function subscribe(listener: () => void) {
  listeners.add(listener);
  addEventListener("popstate", listener);
  return () => {
    listeners.delete(listener);
    removeEventListener("popstate", listener);
  };
}

export function navigateTo(
  address: string,
  { isReplacing = false, isKeepingScroll = false } = {},
) {
  if (isReplacing) history.replaceState(null, "", address);
  else history.pushState(null, "", address);
  if (!isKeepingScroll) scrollTo(0, 0);
  for (const listener of listeners) listener();
}

export function useAddress() {
  const address = useSyncExternalStore(
    subscribe,
    () => location.pathname + location.search + location.hash,
  );
  return new URL(address, location.origin);
}

export function Link({
  href,
  ...rest
}: AnchorHTMLAttributes<HTMLAnchorElement> & { href: string }) {
  const onClick = (event: MouseEvent) => {
    const isNewTab =
      event.metaKey || event.ctrlKey || event.shiftKey || event.altKey;
    if (isNewTab || event.button !== 0) return;
    event.preventDefault();
    navigateTo(href);
  };
  return <a href={href} onClick={onClick} {...rest} />;
}
