function run_baselines(infile, outfile)
% Paper baselines with the original MATLAB codes (run in GNU Octave).
%  f-x decon : SeismicLab fx_decon(d, dt, lf, mu, flow, fhigh)  (Sacchi)
%              paper: 40 x 40 windows, 80% overlap, filter length 5,
%              prewhitening 0.01, 0-100 Hz
%  LDRR      : MATdrr drr3d(D, flow, fhigh, dt, N, K, verb) in local windows
%              paper: rank N = 2, damping K = 4, 50 x 20 windows, 50% overlap
%              (frequency band not given in the paper: full band 0-Nyquist)
% Windows are blended with a tapered weight (0.1 + 0.9 * Hann) and
% normalised by the summed weights.
  here = fileparts(mfilename('fullpath'));
  addpath(fullfile(here, '..', 'third_party', 'SeismicLab', 'codes', 'fx_decon'));
  addpath(fullfile(here, '..', 'third_party', 'MATdrr', 'matdrr'));
  S = load(infile);
  x = double(S.noisy); dt = double(S.dt);
  fny = 0.5 / dt;
  fx_op   = @(b) fx_decon(b, dt, 5, 0.01, 0, min(100, fny));
  ldrr_op = @(b) squeeze(drr3d(b, 0, fny, dt, 2, 4, 0));
  if ndims(x) == 3                       % synthetic: (n, 128, 128) patches
    n = size(x, 1); fx = zeros(size(x)); ldrr = zeros(size(x));
    tic; for i = 1:n, fx(i,:,:)   = winproc(squeeze(x(i,:,:)), 40, 40, 8, 8, fx_op); end; t_fx = toc;
    tic; for i = 1:n, ldrr(i,:,:) = winproc(squeeze(x(i,:,:)), 50, 20, 25, 10, ldrr_op); end; t_ldrr = toc;
  else                                   % field: one 2D section (time x trace)
    tic; fx   = winproc(x, 40, 40, 8, 8, fx_op);     t_fx = toc;
    tic; ldrr = winproc(x, 50, 20, 25, 10, ldrr_op); t_ldrr = toc;
  end
  save('-v7', outfile, 'fx', 'ldrr', 't_fx', 't_ldrr', 'dt');
  printf('%s: f-x %.1f s, LDRR %.1f s\n', infile, t_fx, t_ldrr);
end

function out = winproc(d, n1w, n2w, s1, s2, op)
  [n1, n2] = size(d); n1w = min(n1w, n1); n2w = min(n2w, n2);
  p1 = unique([1:s1:(n1 - n1w + 1), n1 - n1w + 1]);
  p2 = unique([1:s2:(n2 - n2w + 1), n2 - n2w + 1]);
  w = (0.1 + 0.9 * hanning(n1w)) * (0.1 + 0.9 * hanning(n2w))';
  out = zeros(n1, n2); ws = zeros(n1, n2);
  for i = p1
    for j = p2
      r = op(d(i:i+n1w-1, j:j+n2w-1));
      out(i:i+n1w-1, j:j+n2w-1) += w .* real(r(1:n1w, 1:n2w));
      ws(i:i+n1w-1, j:j+n2w-1)  += w;
    end
  end
  out = out ./ ws;
end
