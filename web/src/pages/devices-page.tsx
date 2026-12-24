import { useState } from "react";
import { encode } from "uqr";
import { getDeviceLink, signOut } from "../api";
import { localTime } from "../format";
import { Link, navigateTo } from "../router";
import { useSession } from "../session";

export function DevicesPage() {
  const { status, updateStatus } = useSession();
  const [link, setLink] = useState<{ url: string; expires_at: string }>();
  const [copyNote, setCopyNote] = useState("");
  const [problem, setProblem] = useState<string>();

  const onNewLink = async () => {
    setProblem(undefined);
    setCopyNote("");
    try {
      setLink(await getDeviceLink());
    } catch (error) {
      setProblem((error as Error).message);
    }
  };
  const onCopy = async (url: string) => {
    try {
      await navigator.clipboard.writeText(url);
      setCopyNote("Copied.");
    } catch {
      setCopyNote("This browser did not copy it. Scan the code instead.");
    }
  };
  const onSignOut = async () => {
    try {
      await signOut();
      await updateStatus();
      navigateTo("/");
    } catch (error) {
      setProblem((error as Error).message);
    }
  };

  return (
    <div className="message">
      <title>Add a device - DGFX models</title>
      <h1>Add a device</h1>
      {!status.signed_in && (
        <>
          <p className="lead">Sign in on this device first.</p>
          <Link href="/sign-in" className="button">
            Sign in
          </Link>
        </>
      )}
      {status.signed_in && !link && (
        <>
          <p className="lead">Scan a code with your phone to sign it in.</p>
          <button
            type="button"
            className="button button-main"
            onClick={onNewLink}
          >
            Show the code
          </button>
        </>
      )}
      {status.signed_in && link && (
        <>
          <p className="lead">Scan this with the camera of the new device.</p>
          <QrCode text={link.url} />
          <p>
            It works once, until {localTime(link.expires_at)}. Whoever opens it
            can start runs in your name.
          </p>
          <div className="buttons">
            <button
              type="button"
              className="button"
              onClick={() => onCopy(link.url)}
            >
              Copy the link
            </button>
            <button type="button" className="button" onClick={onNewLink}>
              New code
            </button>
          </div>
          <p role="status">{copyNote}</p>
        </>
      )}
      {problem && (
        <p className="problem" role="alert">
          {problem}
        </p>
      )}
      {status.signed_in && (
        <p className="sign-out">
          <button type="button" className="text-button" onClick={onSignOut}>
            Sign out on this device
          </button>
        </p>
      )}
    </div>
  );
}

function QrCode({ text }: { text: string }) {
  const { data, size } = encode(text, { ecc: "M", border: 2 });
  const path = data
    .flatMap((row, y) =>
      row.map((isDark, x) => (isDark ? `M${x} ${y}h1v1h-1z` : "")),
    )
    .join("");
  return (
    <svg
      className="qr"
      viewBox={`0 0 ${size} ${size}`}
      role="img"
      aria-label="QR code with a sign-in link"
      shapeRendering="crispEdges"
    >
      <path d={path} />
    </svg>
  );
}
