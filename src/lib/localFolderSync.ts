export interface LocalFolderEntry {
  name: string;
  sizeBytes: number;
  lastModified: number;
}

interface FileSystemWritableLike {
  write: (data: string) => Promise<void>;
  close: () => Promise<void>;
}

interface FileSystemFileHandleLike {
  kind: 'file';
  name: string;
  getFile: () => Promise<File>;
  createWritable: () => Promise<FileSystemWritableLike>;
}

export interface FileSystemDirectoryHandleLike {
  kind: 'directory';
  name: string;
  getFileHandle: (
    name: string,
    opts?: { create?: boolean }
  ) => Promise<FileSystemFileHandleLike>;
  values: () => AsyncIterable<FileSystemFileHandleLike | { kind: 'directory'; name: string }>;
}

export function isLocalFolderSyncSupported(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof (window as unknown as { showDirectoryPicker?: unknown }).showDirectoryPicker ===
      'function'
  );
}

export async function pickLocalFolder(): Promise<FileSystemDirectoryHandleLike> {
  const picker = (
    window as unknown as {
      showDirectoryPicker?: (opts?: { mode?: string }) => Promise<FileSystemDirectoryHandleLike>;
    }
  ).showDirectoryPicker;
  if (!picker) {
    throw new Error(
      'Direct folder mounting works in Chrome, Edge, or Brave on desktop. Use file download on mobile/Safari.'
    );
  }
  return await picker({ mode: 'readwrite' });
}

export async function writeFileToLocalFolder(
  handle: FileSystemDirectoryHandleLike,
  filename: string,
  content: string
): Promise<void> {
  const safeName = filename.replace(/[\\/:*?"<>|]/g, '-').slice(0, 140) || 'model-output.json';
  const fileHandle = await handle.getFileHandle(safeName, { create: true });
  const writable = await fileHandle.createWritable();
  await writable.write(content);
  await writable.close();
}

export async function listLocalFolderFiles(
  handle: FileSystemDirectoryHandleLike
): Promise<LocalFolderEntry[]> {
  const items: LocalFolderEntry[] = [];
  for await (const entry of handle.values()) {
    if (entry.kind === 'file') {
      try {
        const file = await entry.getFile();
        items.push({
          name: file.name,
          sizeBytes: file.size,
          lastModified: file.lastModified,
        });
      } catch {
        // skip unreadable entries
      }
    }
  }
  return items.sort((a, b) => b.lastModified - a.lastModified).slice(0, 50);
}

export async function getBrowserStorageEstimate(): Promise<{
  usageBytes: number;
  quotaBytes: number;
} | null> {
  if (typeof navigator === 'undefined' || !navigator.storage?.estimate) return null;
  try {
    const est = await navigator.storage.estimate();
    return {
      usageBytes: est.usage ?? 0,
      quotaBytes: est.quota ?? 0,
    };
  } catch {
    return null;
  }
}
