function out = servo_dh(in, direction)
% direction 'to_dh':    servo deg -> DH deg ;  'to_servo': DH deg -> servo deg
% 'to_enc': DH deg -> encoder counts ;        'from_enc': encoder counts -> DH deg
P = robot_params();
switch direction
    case 'to_dh',    out = in .* P.sign + P.offset;
    case 'to_servo', out = (in - P.offset) .* P.sign;
    case 'to_enc',   out = round(((in - P.offset) .* P.sign) * 4096/360);
    case 'from_enc', out = (in*360/4096) .* P.sign + P.offset;
end
end
