// Standalone Mono driver for the exact C# producer and native worker. No Unity Player.
using System;
using System.IO;
using System.Threading;

static class CameraWorkerReplay
{
    public static void Main(string[] args)
    {
        string[] names = {"front-640", "right-320", "left-320", "rear-320"};
        var frames = Array.ConvertAll(names, name =>
            File.ReadAllBytes(Path.Combine(args[0], name + ".rgba")));
        int n = int.Parse(args[1]);
        int mode = int.Parse(args[2]);
        if ((mode != 0 && mode != 3) || n < 1 || n > 600) throw new ArgumentException();
        var starts = new long[n];
        var ends = new long[n];
        var copies = new byte[][] {new byte[640*480*4], new byte[320*240*4]};
        using (var stream = Console.OpenStandardOutput())
        using (var log = new StreamWriter(new FileStream(args[4], FileMode.CreateNew)))
        {
            var worker = new CameraWorker(stream, args[3] == "1");
            long epoch = CameraWorker.Now();
            using (worker)
            {
                for (int i = 0; i < n; ++i)
                {
                    long due = epoch + i*1000000000L/60;
                    long remaining = due - CameraWorker.Now();
                    if (remaining >= 1000000) Thread.Sleep((int)(remaining/1000000));
                    while (CameraWorker.Now() < due) Thread.Yield();
                    starts[i] = CameraWorker.Now();
                    for (int v = 0; v <= mode; ++v)
                    {
                        if (v == 0 ? (i%5 != 0 && i%5 != 2) : (i%6 != (v-1)*2)) continue;
                        // Match the managed staging copy from a Unity readback.
                        var scratch = copies[v == 0 ? 0 : 1];
                        Buffer.BlockCopy(frames[v], 0, scratch, 0, scratch.Length);
                        worker.Submit(v, i, starts[i], scratch, v == 0 ? 640 : 320);
                    }
                    ends[i] = CameraWorker.Now();
                }
            }
            log.WriteLine(epoch);
            log.WriteLine(string.Join(",", worker.Counts));
            for (int i = 0; i < n; ++i) log.WriteLine(starts[i] + "," + ends[i]);
        }
    }
}
