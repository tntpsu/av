// Development-only adapter, compiled into a disposable Editor or a standalone replay.
// All Unity API calls stay on the caller. No compression or blocking stream I/O there.
using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;

public sealed class CameraWorker : IDisposable
{
    const string Lib = "CameraWorker";
    [DllImport(Lib, EntryPoint="camera_now")] public static extern long Now();
    [DllImport(Lib)] static extern IntPtr camera_create(int background, long ageNs);
    [DllImport(Lib)] static extern int camera_submit(IntPtr handle, int view, long seq,
        long origin, [In] byte[] rgba, int length, int width, int height);
    [DllImport(Lib)] static extern int camera_take(IntPtr handle, [Out] byte[] dest,
        int capacity, [Out] long[] fields, int timeoutMs);
    [DllImport(Lib)] static extern void camera_finish(IntPtr handle);
    [DllImport(Lib)] static extern void camera_destroy(IntPtr handle, [Out] long[] counts);

    readonly Thread sender;
    readonly Stream stream;
    IntPtr ptr;
    volatile Exception error;
    public readonly long[] Counts = new long[6];

    public CameraWorker(Stream output, bool background)
    {
        if (!BitConverter.IsLittleEndian || output == null || !output.CanWrite)
            throw new ArgumentException("A writable stream and little-endian host are required");
        stream = output;
        ptr = camera_create(background ? 1 : 0, 100000000L);
        if (ptr == IntPtr.Zero) throw new InvalidOperationException("Camera init failed");
        sender = new Thread(Send) {IsBackground = true, Name = "Camera JPEG transfer"};
        try { sender.Start(); }
        catch { camera_destroy(ptr, Counts); ptr = IntPtr.Zero; throw; }
    }

    // The managed buffer can be reused after the native worker owns its copy.
    public void Submit(int view, long sequence, long origin, byte[] rgba, int width)
    {
        if (error != null) throw new IOException("Camera sender failed", error);
        if (ptr == IntPtr.Zero || camera_submit(ptr, view, sequence, origin,
                rgba, rgba.Length, width, width*3/4) < 0)
            throw new ArgumentException("Invalid camera submission");
    }

    void Send()
    {
        try
        {
            var bytes = new byte[640*480*4];
            var fields = new long[9];
            var packet = new byte[bytes.Length + 76];
            for (;;)
            {
                int size = camera_take(ptr, bytes, bytes.Length, fields, 50);
                if (size == -2) return;
                if (size == 0) continue;
                if (size < 0) throw new IOException("Camera read failed");
                fields[8] = Now();
                // Network-order record length, nine little-endian int64 fields, JPEG.
                int n = size + 72;
                for (int i = 0; i < 4; i++) packet[i] = (byte)(n >> (24 - 8*i));
                Buffer.BlockCopy(fields, 0, packet, 4, 72);
                Buffer.BlockCopy(bytes, 0, packet, 76, size);
                stream.Write(packet, 0, size + 76);
            }
        }
        catch (Exception e) { error = e; }
    }

    public void Dispose()
    {
        if (ptr == IntPtr.Zero) return;
        camera_finish(ptr);
        sender.Join();
        camera_destroy(ptr, Counts);
        ptr = IntPtr.Zero;
        if (error != null) throw new IOException("Camera transfer failed", error);
    }
}
