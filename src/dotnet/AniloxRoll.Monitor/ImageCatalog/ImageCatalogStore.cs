using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using AniloxRoll.Monitor.Core.Services;

namespace AniloxRoll.Monitor.Core.Data
{
    internal enum ImageCatalogState
    {
        Disabled,
        Missing,
        Hit,
        Stale,
        Corrupt
    }

    internal sealed class ImageCatalogDayStamp
    {
        public string RelativePath { get; set; }
        public string FullPath { get; set; }
        public DateTime Day { get; set; }
        public long LastWriteUtcTicks { get; set; }
    }

    internal sealed class ImageCatalogProbe
    {
        public ImageCatalogState State { get; set; }
        public ImageMetadata[] Metadata { get; set; } = new ImageMetadata[0];
        public List<ImageCatalogDayStamp> CurrentDays { get; set; } =
            new List<ImageCatalogDayStamp>();
        public HashSet<DateTime> ChangedDays { get; set; } =
            new HashSet<DateTime>();
        public long ElapsedMilliseconds { get; set; }
        public bool CanReuse =>
            State == ImageCatalogState.Hit || State == ImageCatalogState.Stale;
    }

    /// <summary>
    /// Rebuildable image-path catalog. Images and capture archives remain the source of truth.
    ///
    /// State + event -> action:
    /// Missing + load -> full scan + atomic save.
    /// Hit + load -> deserialize only.
    /// Stale + load -> reuse unchanged days + rescan changed days + atomic replace.
    /// Corrupt/version mismatch + load -> full scan + atomic replace.
    /// Non-standard folder layout + load -> full scan without persistence.
    /// </summary>
    internal static class ImageCatalogStore
    {
        internal const string FileName = ".picoater-image-catalog-v1.bin";
        private const int Magic = 0x50494349; // PICI
        private const int FormatVersion = 1;
        private const int MaxDayCount = 100000;
        private const int MaxMetadataCount = 10000000;

        public static ImageCatalogProbe Probe(string rootPath)
        {
            var watch = Stopwatch.StartNew();
            var probe = new ImageCatalogProbe();
            string root = NormalizeRoot(rootPath);
            probe.CurrentDays = DiscoverDays(root);
            if (probe.CurrentDays.Count == 0)
            {
                probe.State = ImageCatalogState.Disabled;
                probe.ElapsedMilliseconds = watch.ElapsedMilliseconds;
                return probe;
            }

            string path = Path.Combine(root, FileName);
            if (!File.Exists(path))
            {
                probe.State = ImageCatalogState.Missing;
                probe.ElapsedMilliseconds = watch.ElapsedMilliseconds;
                return probe;
            }

            try
            {
                Dictionary<string, long> storedDays;
                probe.Metadata = Read(path, root, out storedDays);
                var currentByPath = probe.CurrentDays.ToDictionary(
                    day => day.RelativePath,
                    day => day,
                    StringComparer.OrdinalIgnoreCase);

                foreach (ImageCatalogDayStamp current in probe.CurrentDays)
                {
                    if (!storedDays.TryGetValue(
                            current.RelativePath, out long storedTicks) ||
                        storedTicks != current.LastWriteUtcTicks)
                    {
                        probe.ChangedDays.Add(current.Day);
                    }
                }

                foreach (string storedPath in storedDays.Keys)
                {
                    if (currentByPath.ContainsKey(storedPath)) continue;
                    if (TryParseDayPath(storedPath, out DateTime deletedDay))
                        probe.ChangedDays.Add(deletedDay);
                }

                probe.State = probe.ChangedDays.Count == 0
                    ? ImageCatalogState.Hit
                    : ImageCatalogState.Stale;
            }
            catch (Exception ex)
            {
                Trace.WriteLine(
                    $"[ImageCatalogStore.Probe] {path}: " +
                    $"{ex.GetType().Name}: {ex.Message}");
                probe.Metadata = new ImageMetadata[0];
                probe.ChangedDays.Clear();
                probe.State = ImageCatalogState.Corrupt;
            }

            probe.ElapsedMilliseconds = watch.ElapsedMilliseconds;
            return probe;
        }

        public static bool Save(
            string rootPath,
            IList<ImageCatalogDayStamp> days,
            IList<ImageMetadata> metadata)
        {
            if (days == null || days.Count == 0 || metadata == null) return false;
            string root = NormalizeRoot(rootPath);
            string path = Path.Combine(root, FileName);
            string tempPath = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
            try
            {
                using (var stream = new FileStream(
                    tempPath, FileMode.CreateNew, FileAccess.Write, FileShare.None,
                    1024 * 1024, FileOptions.SequentialScan))
                using (var writer = new BinaryWriter(stream, Encoding.UTF8))
                {
                    writer.Write(Magic);
                    writer.Write(FormatVersion);
                    writer.Write(root);
                    writer.Write(days.Count);
                    foreach (ImageCatalogDayStamp day in days)
                    {
                        writer.Write(day.RelativePath ?? string.Empty);
                        writer.Write(day.LastWriteUtcTicks);
                    }

                    writer.Write(metadata.Count);
                    foreach (ImageMetadata item in metadata)
                        WriteMetadata(writer, root, item);
                    writer.Flush();
                    stream.Flush(true);
                }

                if (File.Exists(path))
                    File.Replace(tempPath, path, null, true);
                else
                    File.Move(tempPath, path);
                return true;
            }
            catch (Exception ex)
            {
                Trace.WriteLine(
                    $"[ImageCatalogStore.Save] {path}: " +
                    $"{ex.GetType().Name}: {ex.Message}");
                return false;
            }
            finally
            {
                try { if (File.Exists(tempPath)) File.Delete(tempPath); }
                catch { }
            }
        }

        private static ImageMetadata[] Read(
            string path,
            string root,
            out Dictionary<string, long> days)
        {
            using (var stream = new FileStream(
                path, FileMode.Open, FileAccess.Read, FileShare.Read,
                1024 * 1024, FileOptions.SequentialScan))
            using (var reader = new BinaryReader(stream, Encoding.UTF8))
            {
                if (reader.ReadInt32() != Magic)
                    throw new InvalidDataException("Catalog magic does not match.");
                if (reader.ReadInt32() != FormatVersion)
                    throw new InvalidDataException("Catalog version is unsupported.");
                string storedRoot = NormalizeRoot(reader.ReadString());
                if (!string.Equals(storedRoot, root, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("Catalog root does not match.");

                int dayCount = reader.ReadInt32();
                if (dayCount < 0 || dayCount > MaxDayCount)
                    throw new InvalidDataException("Catalog day count is invalid.");
                days = new Dictionary<string, long>(
                    dayCount, StringComparer.OrdinalIgnoreCase);
                for (int i = 0; i < dayCount; i++)
                    days[reader.ReadString()] = reader.ReadInt64();

                int metadataCount = reader.ReadInt32();
                if (metadataCount < 0 || metadataCount > MaxMetadataCount)
                    throw new InvalidDataException("Catalog entry count is invalid.");
                var metadata = new ImageMetadata[metadataCount];
                for (int i = 0; i < metadataCount; i++)
                    metadata[i] = ReadMetadata(reader, root);
                if (stream.Position != stream.Length)
                    throw new InvalidDataException("Catalog contains trailing data.");
                return metadata;
            }
        }

        private static void WriteMetadata(
            BinaryWriter writer, string root, ImageMetadata item)
        {
            if (item == null) throw new InvalidDataException("Catalog entry is null.");
            writer.Write(item.Timestamp.Ticks);
            writer.Write(item.CameraId);

            if (CaptureArchiveStore.IsVirtualPath(item.FullPath) &&
                CaptureArchiveStore.TryGetArchivePath(
                    item.FullPath, out string archivePath))
            {
                writer.Write((byte)1);
                writer.Write(MakeRelative(root, archivePath));
                writer.Write(
                    CaptureArchiveStore.GetVirtualBaseName(item.FullPath) ?? string.Empty);
                return;
            }

            writer.Write((byte)0);
            writer.Write(MakeRelative(root, item.FullPath));
        }

        private static ImageMetadata ReadMetadata(BinaryReader reader, string root)
        {
            var timestamp = new DateTime(reader.ReadInt64());
            int cameraId = reader.ReadInt32();
            byte pathKind = reader.ReadByte();
            string relativePath = reader.ReadString();
            string fullPath = Path.GetFullPath(Path.Combine(root, relativePath));
            if (!IsUnderRoot(root, fullPath))
                throw new InvalidDataException("Catalog path escapes its root.");
            if (pathKind == 1)
            {
                string baseName = reader.ReadString();
                fullPath = CaptureArchiveStore.CreateVirtualRawPath(fullPath, baseName);
            }
            else if (pathKind != 0)
            {
                throw new InvalidDataException("Catalog path kind is invalid.");
            }

            return CreateMetadata(fullPath, timestamp, cameraId);
        }

        private static ImageMetadata CreateMetadata(
            string path, DateTime timestamp, int cameraId)
        {
            return new ImageMetadata
            {
                FullPath = path,
                Year = timestamp.ToString("yyyy", CultureInfo.InvariantCulture),
                Month = timestamp.ToString("MM", CultureInfo.InvariantCulture),
                Day = timestamp.ToString("dd", CultureInfo.InvariantCulture),
                Hour = timestamp.ToString("HH", CultureInfo.InvariantCulture),
                Minute = timestamp.ToString("mm", CultureInfo.InvariantCulture),
                Second = timestamp.ToString("ss", CultureInfo.InvariantCulture),
                Millisecond = timestamp.ToString("fff", CultureInfo.InvariantCulture),
                CameraId = cameraId,
                Timestamp = timestamp
            };
        }

        private static List<ImageCatalogDayStamp> DiscoverDays(string root)
        {
            var result = new List<ImageCatalogDayStamp>();
            try
            {
                foreach (string yearPath in Directory.EnumerateDirectories(root))
                {
                    string year = Path.GetFileName(yearPath);
                    if (!IsDigits(year, 4)) continue;
                    foreach (string monthPath in Directory.EnumerateDirectories(yearPath))
                    {
                        string month = Path.GetFileName(monthPath);
                        if (!IsDigits(month, 6) ||
                            !month.StartsWith(year, StringComparison.Ordinal))
                            continue;
                        foreach (string dayPath in Directory.EnumerateDirectories(monthPath))
                        {
                            string dayName = Path.GetFileName(dayPath);
                            if (!IsDigits(dayName, 8) ||
                                !dayName.StartsWith(month, StringComparison.Ordinal) ||
                                !DateTime.TryParseExact(
                                    dayName, "yyyyMMdd", CultureInfo.InvariantCulture,
                                    DateTimeStyles.None, out DateTime day))
                                continue;
                            result.Add(new ImageCatalogDayStamp
                            {
                                RelativePath = Path.Combine(year, month, dayName),
                                FullPath = dayPath,
                                Day = day,
                                LastWriteUtcTicks = ComputeDayStamp(
                                    monthPath, dayPath, dayName)
                            });
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                Trace.WriteLine(
                    $"[ImageCatalogStore.DiscoverDays] {root}: " +
                    $"{ex.GetType().Name}: {ex.Message}");
                result.Clear();
            }
            result.Sort((left, right) => left.Day.CompareTo(right.Day));
            return result;
        }

        private static long ComputeDayStamp(
            string monthPath, string dayPath, string dayName)
        {
            long directoryTicks = Directory.GetLastWriteTimeUtc(dayPath).Ticks;
            string csvPath = Path.Combine(monthPath, dayName + ".csv");
            long csvTicks = File.Exists(csvPath)
                ? File.GetLastWriteTimeUtc(csvPath).Ticks
                : 0L;
            unchecked
            {
                // Track both sources independently. Daily CSV files are siblings of the
                // image directory, so changing one does not update the other's timestamp.
                return (directoryTicks * 397L) ^ csvTicks;
            }
        }

        private static bool TryParseDayPath(string relativePath, out DateTime day)
        {
            day = default(DateTime);
            string name = Path.GetFileName(relativePath);
            return DateTime.TryParseExact(
                name, "yyyyMMdd", CultureInfo.InvariantCulture,
                DateTimeStyles.None, out day);
        }

        private static bool IsDigits(string value, int length)
        {
            if (string.IsNullOrEmpty(value) || value.Length != length) return false;
            for (int i = 0; i < value.Length; i++)
                if (value[i] < '0' || value[i] > '9') return false;
            return true;
        }

        private static string MakeRelative(string root, string path)
        {
            string fullPath = Path.GetFullPath(path);
            if (!IsUnderRoot(root, fullPath))
                throw new InvalidDataException("Catalog source path is outside its root.");
            return fullPath.Substring(root.Length).TrimStart(
                Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        }

        private static bool IsUnderRoot(string root, string path)
        {
            if (string.Equals(root, path, StringComparison.OrdinalIgnoreCase)) return true;
            string prefix = root + Path.DirectorySeparatorChar;
            return path.StartsWith(prefix, StringComparison.OrdinalIgnoreCase);
        }

        private static string NormalizeRoot(string path)
        {
            return Path.GetFullPath(path ?? string.Empty).TrimEnd(
                Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        }
    }
}
