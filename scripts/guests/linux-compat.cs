using System;
using System.Threading;

internal static class LinuxCompat
{
    private static long counter;

    private static void Main()
    {
        var worker = new Thread(() =>
        {
            for (var index = 0; index < 100000; ++index)
            {
                counter += index;
            }
        });
        worker.Start();
        worker.Join();

        for (var index = 0; index < 32; ++index)
        {
            var buffer = new byte[1024 * 1024];
            buffer[index] = (byte)index;
        }
        GC.Collect();
        GC.WaitForPendingFinalizers();

        if (counter != 4999950000L)
        {
            Environment.Exit(1);
        }
        Console.WriteLine("managed-runtime-ok");
    }
}
