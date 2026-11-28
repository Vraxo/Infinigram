using System.Globalization;
using System.Text;

namespace Infinigram.Benchmarks.Runner;

internal static partial class TransferInferenceRunner
{
    private static InferenceSummary AnalyzeMode(
        PairResult[,] results,
        IReadOnlyList<CorpusData> corpora,
        int blockCount,
        int bootstrapReplicates,
        long seed)
    {
        double ff = GetPointEstimate(
            results, corpora, CorpusGroup.Fiction, CorpusGroup.Fiction, false);
        double fn = GetPointEstimate(
            results, corpora, CorpusGroup.Fiction, CorpusGroup.Nonfiction, false);
        double nf = GetPointEstimate(
            results, corpora, CorpusGroup.Nonfiction, CorpusGroup.Fiction, false);
        double nn = GetPointEstimate(
            results, corpora, CorpusGroup.Nonfiction, CorpusGroup.Nonfiction, false);

        double lexicalFf = GetPointEstimate(
            results, corpora, CorpusGroup.Fiction, CorpusGroup.Fiction, true);
        double lexicalFn = GetPointEstimate(
            results, corpora, CorpusGroup.Fiction, CorpusGroup.Nonfiction, true);
        double lexicalNf = GetPointEstimate(
            results, corpora, CorpusGroup.Nonfiction, CorpusGroup.Fiction, true);
        double lexicalNn = GetPointEstimate(
            results, corpora, CorpusGroup.Nonfiction, CorpusGroup.Nonfiction, true);

        var random = new StableRandom(unchecked((ulong)seed));
        var fullSamples = new BootstrapCellSamples(bootstrapReplicates);
        var lexicalSamples = new BootstrapCellSamples(bootstrapReplicates);

        for (int replicate = 0; replicate < bootstrapReplicates; replicate++)
        {
            BootstrapReplicate sample = ResampleAllCells(
                results, corpora, blockCount, random);

            fullSamples.Set(replicate,
                sample.FictionToFiction,
                sample.FictionToNonfiction,
                sample.NonfictionToFiction,
                sample.NonfictionToNonfiction);

            lexicalSamples.Set(replicate,
                sample.LexicalFictionToFiction,
                sample.LexicalFictionToNonfiction,
                sample.LexicalNonfictionToFiction,
                sample.LexicalNonfictionToNonfiction);
        }

        return new InferenceSummary(
            CreateMetricSummary(ff, fn, nf, nn, fullSamples),
            CreateMetricSummary(
                lexicalFf, lexicalFn, lexicalNf, lexicalNn, lexicalSamples));
    }

    private static InferenceMetricSummary CreateMetricSummary(
        double ff,
        double fn,
        double nf,
        double nn,
        BootstrapCellSamples samples)
    {
        var diagonalSamples = new double[samples.Count];
        var fictionTargetAdvantageSamples = new double[samples.Count];
        var nonfictionTargetAdvantageSamples = new double[samples.Count];
        var interactionSamples = new double[samples.Count];

        for (int index = 0; index < samples.Count; index++)
        {
            diagonalSamples[index] =
                samples.NonfictionToNonfiction[index] -
                samples.FictionToFiction[index];
            fictionTargetAdvantageSamples[index] =
                samples.NonfictionToFiction[index] -
                samples.FictionToFiction[index];
            nonfictionTargetAdvantageSamples[index] =
                samples.NonfictionToNonfiction[index] -
                samples.FictionToNonfiction[index];
            interactionSamples[index] =
                nonfictionTargetAdvantageSamples[index] -
                fictionTargetAdvantageSamples[index];
        }

        return new InferenceMetricSummary(
            new Estimate(ff, GetInterval(samples.FictionToFiction)),
            new Estimate(fn, GetInterval(samples.FictionToNonfiction)),
            new Estimate(nf, GetInterval(samples.NonfictionToFiction)),
            new Estimate(nn, GetInterval(samples.NonfictionToNonfiction)),
            new Estimate(nn - ff, GetInterval(diagonalSamples)),
            new Estimate(nf - ff, GetInterval(fictionTargetAdvantageSamples)),
            new Estimate(nn - fn, GetInterval(nonfictionTargetAdvantageSamples)),
            new Estimate(
                (nn - fn) - (nf - ff),
                GetInterval(interactionSamples)));
    }

    private static double GetPointEstimate(
        PairResult[,] results,
        IReadOnlyList<CorpusData> corpora,
        CorpusGroup sourceGroup,
        CorpusGroup targetGroup,
        bool lexicalCandidate)
    {
        var scores = new List<double>();
        foreach (CorpusData target in corpora.Where(corpus => corpus.Group == targetGroup))
        {
            foreach (CorpusData source in corpora.Where(corpus => corpus.Group == sourceGroup))
            {
                if (source.Index != target.Index)
                {
                    PairResult pair = results[source.Index, target.Index];
                    scores.Add(lexicalCandidate
                        ? pair.LexicalCandidateAccuracy
                        : pair.Accuracy);
                }
            }
        }

        return scores.Average();
    }

    private static BootstrapReplicate ResampleAllCells(
        PairResult[,] results,
        IReadOnlyList<CorpusData> corpora,
        int blockCount,
        StableRandom random)
    {
        CorpusData[] fictionBooks = corpora
            .Where(corpus => corpus.Group == CorpusGroup.Fiction)
            .ToArray();
        CorpusData[] nonfictionBooks = corpora
            .Where(corpus => corpus.Group == CorpusGroup.Nonfiction)
            .ToArray();

        CorpusData[] selectedFictionTargets = ResampleBooks(fictionBooks, random);
        CorpusData[] selectedNonfictionTargets = ResampleBooks(nonfictionBooks, random);

        int[] fictionSourceWeights = ResampleSourceWeights(
            fictionBooks, selectedFictionTargets, random);
        int[] nonfictionSourceWeights = ResampleSourceWeights(
            nonfictionBooks, selectedNonfictionTargets, random);

        (double FictionSources, double NonfictionSources) fictionTargets =
            EvaluateResampledTargets(
                results,
                selectedFictionTargets,
                fictionBooks,
                fictionSourceWeights,
                nonfictionBooks,
                nonfictionSourceWeights,
                blockCount,
                random);

        (double FictionSources, double NonfictionSources) nonfictionTargets =
            EvaluateResampledTargets(
                results,
                selectedNonfictionTargets,
                fictionBooks,
                fictionSourceWeights,
                nonfictionBooks,
                nonfictionSourceWeights,
                blockCount,
                random);

        return new BootstrapReplicate(
            fictionTargets.FictionSources,
            nonfictionTargets.FictionSources,
            fictionTargets.NonfictionSources,
            nonfictionTargets.NonfictionSources,
            fictionTargets.FictionSourcesLexical,
            nonfictionTargets.FictionSourcesLexical,
            fictionTargets.NonfictionSourcesLexical,
            nonfictionTargets.NonfictionSourcesLexical);
    }

    private static CorpusData[] ResampleBooks(
        IReadOnlyList<CorpusData> books,
        StableRandom random)
    {
        var selected = new CorpusData[books.Count];
        for (int index = 0; index < selected.Length; index++)
        {
            selected[index] = books[random.NextInt(books.Count)];
        }

        return selected;
    }

    private static int[] ResampleSourceWeights(
        IReadOnlyList<CorpusData> sourceBooks,
        IReadOnlyList<CorpusData> sameGenreTargets,
        StableRandom random)
    {
        var weights = new int[sourceBooks.Count];
        bool hasEligibleSource;
        do
        {
            Array.Clear(weights);
            for (int draw = 0; draw < sourceBooks.Count; draw++)
            {
                weights[random.NextInt(sourceBooks.Count)]++;
            }

            hasEligibleSource = true;
            foreach (CorpusData target in sameGenreTargets)
            {
                int eligibleWeight = 0;
                for (int sourceIndex = 0; sourceIndex < sourceBooks.Count; sourceIndex++)
                {
                    if (sourceBooks[sourceIndex].Index != target.Index)
                    {
                        eligibleWeight += weights[sourceIndex];
                    }
                }

                if (eligibleWeight == 0)
                {
                    hasEligibleSource = false;
                    break;
                }
            }
        }
        while (!hasEligibleSource);

        return weights;
    }

    private static ResampledTargetSummary EvaluateResampledTargets(
        PairResult[,] results,
        IReadOnlyList<CorpusData> selectedTargets,
        IReadOnlyList<CorpusData> fictionSources,
        IReadOnlyList<int> fictionSourceWeights,
        IReadOnlyList<CorpusData> nonfictionSources,
        IReadOnlyList<int> nonfictionSourceWeights,
        int blockCount,
        StableRandom random)
    {
        double fictionTotal = 0.0;
        double nonfictionTotal = 0.0;
        double lexicalFictionTotal = 0.0;
        double lexicalNonfictionTotal = 0.0;

        foreach (CorpusData target in selectedTargets)
        {
            var selectedBlocks = new int[blockCount];
            for (int block = 0; block < blockCount; block++)
            {
                selectedBlocks[block] = random.NextInt(blockCount);
            }

            fictionTotal += GetSourceMean(
                results, target, fictionSources, fictionSourceWeights,
                selectedBlocks, lexicalCandidate: false);
            nonfictionTotal += GetSourceMean(
                results, target, nonfictionSources, nonfictionSourceWeights,
                selectedBlocks, lexicalCandidate: false);
            lexicalFictionTotal += GetSourceMean(
                results, target, fictionSources, fictionSourceWeights,
                selectedBlocks, lexicalCandidate: true);
            lexicalNonfictionTotal += GetSourceMean(
                results, target, nonfictionSources, nonfictionSourceWeights,
                selectedBlocks, lexicalCandidate: true);
        }

        return new ResampledTargetSummary(
            fictionTotal / selectedTargets.Count,
            nonfictionTotal / selectedTargets.Count,
            lexicalFictionTotal / selectedTargets.Count,
            lexicalNonfictionTotal / selectedTargets.Count);
    }

    private static double GetSourceMean(
        PairResult[,] results,
        CorpusData target,
        IReadOnlyList<CorpusData> sourceBooks,
        IReadOnlyList<int> sourceWeights,
        IReadOnlyList<int> selectedBlocks,
        bool lexicalCandidate)
    {
        double total = 0.0;
        int weightTotal = 0;

        for (int sourceIndex = 0; sourceIndex < sourceBooks.Count; sourceIndex++)
        {
            CorpusData source = sourceBooks[sourceIndex];
            int weight = sourceWeights[sourceIndex];
            if (weight == 0 || source.Index == target.Index)
            {
                continue;
            }

            total += weight * GetBlockAccuracy(
                results[source.Index, target.Index], selectedBlocks, lexicalCandidate);
            weightTotal += weight;
        }

        return weightTotal == 0 ? 0.0 : total / weightTotal;
    }

    private static double GetBlockAccuracy(
        PairResult pair,
        IReadOnlyList<int> selectedBlocks,
        bool lexicalCandidate)
    {
        double total = 0.0;
        int count = 0;
        foreach (int block in selectedBlocks)
        {
            BlockObservation observation = pair.Blocks[block];
            if (observation.Total == 0)
            {
                continue;
            }

            int correct = lexicalCandidate
                ? observation.CorrectLexicalCandidate
                : observation.Correct;
            total += correct / (double)observation.Total;
            count++;
        }

        return count == 0 ? 0.0 : total / count;
    }

    private static ConfidenceInterval GetInterval(double[] values)
    {
        Array.Sort(values);
        return new ConfidenceInterval(
            Quantile(values, 0.025),
            Quantile(values, 0.975));
    }

    private static double Quantile(IReadOnlyList<double> sortedValues, double probability)
    {
        double index = (sortedValues.Count - 1) * probability;
        int lower = (int)Math.Floor(index);
        int upper = (int)Math.Ceiling(index);
        double fraction = index - lower;
        return sortedValues[lower] +
            (sortedValues[upper] - sortedValues[lower]) * fraction;
    }

    private sealed record BootstrapReplicate(
        double FictionToFiction,
        double FictionToNonfiction,
        double NonfictionToFiction,
        double NonfictionToNonfiction,
        double LexicalFictionToFiction,
        double LexicalFictionToNonfiction,
        double LexicalNonfictionToFiction,
        double LexicalNonfictionToNonfiction);

    private sealed record ResampledTargetSummary(
        double FictionSources,
        double NonfictionSources,
        double FictionSourcesLexical,
        double NonfictionSourcesLexical);

    private sealed class BootstrapCellSamples(int count)
    {
        internal int Count => FictionToFiction.Length;
        internal double[] FictionToFiction { get; } = new double[count];
        internal double[] FictionToNonfiction { get; } = new double[count];
        internal double[] NonfictionToFiction { get; } = new double[count];
        internal double[] NonfictionToNonfiction { get; } = new double[count];

        internal void Set(
            int index,
            double fictionToFiction,
            double fictionToNonfiction,
            double nonfictionToFiction,
            double nonfictionToNonfiction)
        {
            FictionToFiction[index] = fictionToFiction;
            FictionToNonfiction[index] = fictionToNonfiction;
            NonfictionToFiction[index] = nonfictionToFiction;
            NonfictionToNonfiction[index] = nonfictionToNonfiction;
        }
    }
}
