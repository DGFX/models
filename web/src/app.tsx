import { useEffect, useRef } from "react";
import { DevicesPage } from "./pages/devices-page";
import { ModelPage } from "./pages/model-page";
import { SignInPage } from "./pages/sign-in-page";
import { StartPage } from "./pages/start-page";
import { Link, useAddress } from "./router";
import { SessionProvider, useSession } from "./session";

export function App() {
  return (
    <SessionProvider>
      <Pages />
    </SessionProvider>
  );
}

function Pages() {
  const { models, status } = useSession();
  const { pathname } = useAddress();
  const main = useRef<HTMLElement>(null);
  const openedPath = useRef(pathname);

  useEffect(() => {
    if (openedPath.current === pathname) return;
    openedPath.current = pathname;
    main.current?.focus({ preventScroll: true });
  }, [pathname]);

  const id = pathname.slice(1).replace(/\/$/, "");
  const model = models.find((candidate) => candidate.id === id);

  return (
    <>
      <header className="grid header">
        <Link href="/" className="logo">
          DGFX models
        </Link>
        <Link
          href={status.signed_in ? "/add-device" : "/sign-in"}
          className="account"
        >
          {status.signed_in ? "Add a device" : "Sign in"}
        </Link>
      </header>
      <main className="grid page" ref={main} tabIndex={-1}>
        {id === "" && <StartPage />}
        {id === "sign-in" && <SignInPage />}
        {id === "add-device" && <DevicesPage />}
        {model && <ModelPage key={model.id} model={model} />}
        {id && !model && id !== "sign-in" && id !== "add-device" && (
          <div className="message">
            <title>Not found - DGFX models</title>
            <h1>Not found</h1>
            <p>There is no page at this address.</p>
            <Link href="/" className="button">
              All models
            </Link>
          </div>
        )}
      </main>
    </>
  );
}
