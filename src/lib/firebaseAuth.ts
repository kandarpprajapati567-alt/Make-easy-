import { getApps, initializeApp } from 'firebase/app';
import {
  getAuth,
  GoogleAuthProvider,
  onAuthStateChanged,
  signInWithPopup,
  type User,
} from 'firebase/auth';
import firebaseConfig from '../../firebase-applet-config.json';

export type DriveAccountSlot = 'A' | 'B';

export interface DriveAccountSession {
  slot: DriveAccountSlot;
  uid: string;
  email: string;
  displayName: string;
  accessToken: string; // STRICTLY in-memory only (never localStorage/sessionStorage)
  connectedAt: string;
}

const app = getApps().length > 0 ? getApps()[0] : initializeApp(firebaseConfig);
const auth = getAuth(app);

export const GOOGLE_DRIVE_SCOPES = ['https://www.googleapis.com/auth/drive.file'];

function createDriveProvider(forceAccountPicker = true): GoogleAuthProvider {
  const p = new GoogleAuthProvider();
  for (const scope of GOOGLE_DRIVE_SCOPES) {
    p.addScope(scope);
  }
  if (forceAccountPicker) {
    p.setCustomParameters({ prompt: 'select_account' });
  }
  return p;
}

let isSigningIn = false;
// Both independent Google account tokens stay strictly in JS memory.
const slotSessions: Record<DriveAccountSlot, DriveAccountSession | null> = {
  A: null,
  B: null,
};

export function initGoogleAuth(
  onAuthSuccess: (user: User, token: string) => void,
  onAuthSignedOut: () => void
) {
  return onAuthStateChanged(auth, (user) => {
    if (user && slotSessions.A) {
      onAuthSuccess(user, slotSessions.A.accessToken);
    } else if (!isSigningIn && !slotSessions.A && !slotSessions.B) {
      onAuthSignedOut();
    }
  });
}

/**
 * Authenticates Google Account A or Account B independently using `select_account`.
 * Connecting Account A never implicitly connects Account B.
 */
export async function signInWithGoogleDriveSlot(
  slot: DriveAccountSlot
): Promise<DriveAccountSession> {
  try {
    isSigningIn = true;
    const provider = createDriveProvider(true);
    const result = await signInWithPopup(auth, provider);
    const credential = GoogleAuthProvider.credentialFromResult(result);
    if (!credential?.accessToken) {
      throw new Error(`Google sign-in for Account ${slot} did not return a Drive access token.`);
    }
    const otherSlot: DriveAccountSlot = slot === 'A' ? 'B' : 'A';
    const other = slotSessions[otherSlot];
    const email = result.user.email || '';
    if (other && email && other.email.toLowerCase() === email.toLowerCase()) {
      throw new Error(
        `Account ${otherSlot} is already signed in as ${email}. Please pick your second Google account for Account ${slot}.`
      );
    }
    const session: DriveAccountSession = {
      slot,
      uid: result.user.uid,
      email,
      displayName: result.user.displayName || `Google Account ${slot}`,
      accessToken: credential.accessToken,
      connectedAt: new Date().toISOString(),
    };
    slotSessions[slot] = session;
    return session;
  } finally {
    isSigningIn = false;
  }
}

export async function signInWithGoogleDrive(): Promise<{
  user: User;
  accessToken: string;
}> {
  const session = await signInWithGoogleDriveSlot('A');
  const current = auth.currentUser;
  if (!current) {
    throw new Error('Firebase Auth user unavailable after sign-in.');
  }
  return { user: current, accessToken: session.accessToken };
}

export function getSlotSession(slot: DriveAccountSlot): DriveAccountSession | null {
  return slotSessions[slot];
}

export function getCachedDriveToken(slot: DriveAccountSlot = 'A'): string | null {
  return slotSessions[slot]?.accessToken ?? null;
}

export function clearCachedDriveToken(slot?: DriveAccountSlot): void {
  if (slot) {
    slotSessions[slot] = null;
  } else {
    slotSessions.A = null;
    slotSessions.B = null;
  }
}

export async function signOutGoogleDriveSlot(slot: DriveAccountSlot): Promise<void> {
  slotSessions[slot] = null;
  if (!slotSessions.A && !slotSessions.B) {
    await auth.signOut();
  }
}

export async function signOutGoogleDrive(): Promise<void> {
  slotSessions.A = null;
  slotSessions.B = null;
  await auth.signOut();
}
