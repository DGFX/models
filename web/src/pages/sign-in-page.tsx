import { useState } from "react";
import { signIn } from "../api";
import { Link, navigateTo, useAddress } from "../router";
import { useSession } from "../session";

export function SignInPage() {
  const { status, updateStatus } = useSession();
  const token = useAddress().hash.slice(1);
  const [isSending, setSending] = useState(false);
  const [problem, setProblem] = useState<string>();

  const onSignIn = async () => {
    setSending(true);
    setProblem(undefined);
    try {
      await signIn(token);
      await updateStatus();
      navigateTo("/", { isReplacing: true });
    } catch (error) {
      setProblem((error as Error).message);
      setSending(false);
    }
  };

  return (
    <div className="message">
      <title>Sign in - DGFX models</title>
      <h1>Sign in</h1>
      {token ? (
        <>
          <p className="lead">This link works once and signs in this device.</p>
          <p>Are you in the browser that you want to use? Then press it.</p>
          <button
            type="button"
            className="button button-main"
            disabled={isSending}
            onClick={onSignIn}
          >
            Sign in on this device
          </button>
          {problem && (
            <p className="problem" role="alert">
              {problem}
            </p>
          )}
        </>
      ) : status.signed_in ? (
        <>
          <p className="lead">This device is signed in.</p>
          <Link href="/" className="button button-main">
            All models
          </Link>
        </>
      ) : (
        <>
          <p className="lead">Open your sign-in link on this device.</p>
          <p>
            No link? On a device that is signed in, press "Add a device" and
            scan the code with this one.
          </p>
          <p>You can look at every model and its samples without signing in.</p>
        </>
      )}
    </div>
  );
}
